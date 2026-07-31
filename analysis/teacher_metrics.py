#!/usr/bin/env python3
"""
Teacher Metrics Experiment

Trains a teacher on D_Known (2 epochs), then trains SFT and Self-Distill students on
D_Known ∪ D_Unk. At each epoch checkpoint, measures three metrics comparing the current
model's entity distribution on D_Train against the teacher's entity distribution on
D_Held — all restricted to the teacher's top-k tokens on D_Held (k = 1% of vocab by default).

Conditions (no UUID/random-k; only these three):
  Teacher      — frozen model after 2 epochs on D_Known (horizontal baseline, computed once)
  SFT          — fine-tuned on D_Known ∪ D_Unk with standard cross-entropy
  Self-distill — same data with self-distillation loss (CE + λ·KL(teacher ‖ student))

Metrics (all over the k indices selected by teacher on D_Held):
  NTR    — |topk(z_current_train) ∩ topk(z_teacher_held)| / k
  Rank-ρ — Spearman over train vs held logit values at held top-k indices
  JSD    — JSD between renormalized distributions over those k indices

Also tracks accuracy on D_Held (HighlyKnown subset) and on train known/unknown at each epoch.
Wandb (when enabled): logs NTR, Rank-ρ, JSD, all accuracies, and epoch CE/KL for both SFT and self-distill.

Training defaults match the main experiment script: lr=1e-5, effective batch=128,
epochs=50, λ and τ for self-distillation.

Output: 4-panel plot (NTR, Rank-ρ, JSD, D_Held HighlyKnown accuracy) + CSV/JSON.
"""

import gc
import json
import logging
import random
import re
import sys
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import argparse
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class FlushingStreamHandler(logging.StreamHandler):
    """Handler that flushes after each log so output appears immediately under sbatch/slurm."""

    def emit(self, record):
        super().emit(record)
        self.flush()


# ── Device / model helpers ───────────────────────────────────────────────────────

def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_name: str, device: str, *, grad: bool = False) -> torch.nn.Module:
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    kwargs = dict(torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True)
    if device == "cuda":
        kwargs["device_map"] = {"": 0}
        try:
            kwargs["attn_implementation"] = "flash_attention_2"
        except Exception:
            pass
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if device != "cuda":
        model = model.to(device)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = grad
    if not grad:
        model.eval()
    return model


def load_model_from_checkpoint(checkpoint_path: str, device: str, *, grad: bool = False) -> torch.nn.Module:
    """Load model from a local checkpoint (e.g. teacher). Same device/dtype as load_model."""
    return load_model(checkpoint_path, device, grad=grad)


# ── Data loading ─────────────────────────────────────────────────────────────────

def _category_col(model_name: str, parquet_path: Optional[str] = None) -> str:
    """Pick the right SLiCK category column, mirroring _get_category_column_name."""
    lower = model_name.lower()
    if "qwen2-7b" in lower:
        return "category_Qwen2-7B"
    if "qwen2-1.5b" in lower or "qwen2.5-1.5b" in lower:
        return "category_Qwen2-1.5B" if "qwen2-1.5b" in lower else "category_Qwen2.5-1.5B"
    suffix = model_name.split("/")[-1]
    candidate = f"category_{suffix}"
    if parquet_path:
        try:
            schema_names = set(pq.ParquetFile(parquet_path).schema.names)
            if candidate in schema_names:
                return candidate
            if "category" in schema_names:
                return "category"
        except Exception:
            pass
    return candidate


def load_parquet_data(
    path: str,
    model_name: str,
    include_maybe_known: bool = False,
) -> Tuple[List[Dict], List[Dict], List[Dict], List[Dict]]:
    """Return (train_known, train_unknown, d_train, d_held).

    train_known   — HighlyKnown (+ MaybeKnown if requested) training rows
    train_unknown — Unknown training rows
    d_train       — all training split rows
    d_held        — all dev split rows
    """
    logger.info("Reading parquet file...")
    cat_col = _category_col(model_name, path)
    pf = pq.ParquetFile(path)
    logger.info("Parquet file opened, reading batches...")
    all_rows: List[Dict] = []
    batch_count = 0
    for batch in pf.iter_batches(batch_size=10_000):
        batch_count += 1
        d = batch.to_pydict()
        n = batch.num_rows
        if d:
            all_rows.extend([{k: v[i] for k, v in d.items()} for i in range(n)])
        logger.info("  Parquet batch %d: %d rows (total %d)", batch_count, n, len(all_rows))

    train_rows = [r for r in all_rows if r.get("split") == "train"]
    dev_rows   = [r for r in all_rows if r.get("split") == "dev"]

    known_cats  = {"HighlyKnown", "MaybeKnown"} if include_maybe_known else {"HighlyKnown"}
    train_known   = [r for r in train_rows if r.get(cat_col) in known_cats]
    train_unknown = [r for r in train_rows if r.get(cat_col) == "Unknown"]

    logger.info(
        "Data: %d D_Known, %d D_Unk, %d D_Train total, %d D_Held  [cat_col=%s]",
        len(train_known), len(train_unknown), len(train_rows), len(dev_rows), cat_col,
    )
    return train_known, train_unknown, train_rows, dev_rows


# ── Relation / question templates (mirror the main experiment & generate_synthetic_p17) ─

RELATION_PATTERNS: Dict[str, Tuple[str, str]] = {
    "P17": (r"Which country is (.+?)\s+in\s*\?", "Which country is {entity} in?"),
    "P17_alt": (r"Which country is (.+?)\s+located\s+in\s*\?", "Which country is {entity} in?"),
}


def _filter_by_relation(d_train: List[Dict], relation: str) -> List[Dict]:
    """Return rows from d_train that match the given relation (column or inferred from question)."""
    out: List[Dict] = []
    patterns = [RELATION_PATTERNS.get(relation), RELATION_PATTERNS.get(f"{relation}_alt")]
    patterns = [p for p in patterns if p is not None]
    for r in d_train:
        if r.get("relation") == relation:
            out.append(r)
            continue
        if not patterns:
            continue
        q = (r.get("question") or "").strip()
        for pattern, _ in patterns:
            if re.search(pattern, q, re.IGNORECASE):
                out.append(r)
                break
    return out


def _entity_from_question(question: str, relation: str) -> Optional[str]:
    """Extract entity (e.g. location) from question using relation pattern."""
    q = (question or "").strip()
    for key in (relation, f"{relation}_alt"):
        if key not in RELATION_PATTERNS:
            continue
        pat, _ = RELATION_PATTERNS[key]
        m = re.search(pat, q, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None


def _question_template(relation: str) -> str:
    """Return question template for relation, e.g. 'Which country is {entity} in?' for P17."""
    if relation in RELATION_PATTERNS:
        return RELATION_PATTERNS[relation][1]
    if f"{relation}_alt" in RELATION_PATTERNS:
        return RELATION_PATTERNS[f"{relation}_alt"][1]
    return "Which country is {entity} in?"  # default P17-like


# Synthetic parquet naming: synthetic_{relation}_{places_kind}_places_{countries_kind}_countries_5mil.parquet
SYNTHETIC_PLACES_KIND = {"semantic": "tokenmix", "uuid": "tokenmix_uuid"}
SYNTHETIC_COUNTRIES_KIND = {"semantic": "tokenmix", "uuid": "tokenmix"}


def _synthetic_parquet_path(synthetic_dir: Path, relation: str, key_type: str) -> Path:
    """Path for synthetic parquet: synthetic_p17_<places_kind>_places_<countries_kind>_countries_5mil.parquet."""
    places_kind = SYNTHETIC_PLACES_KIND.get(key_type, "tokenmix")
    countries_kind = SYNTHETIC_COUNTRIES_KIND.get(key_type, "tokenmix")
    return synthetic_dir / f"synthetic_{relation}_{places_kind}_places_{countries_kind}_countries_5mil.parquet"


def load_synthetic_key_examples_from_parquet(
    synthetic_dir: Path,
    relation: str,
    key_type: str,
    max_examples: int,
    rng: random.Random,
) -> List[Dict]:
    """Load key-type examples from parquet. semantic → tokenmix_places_tokenmix_countries, uuid → tokenmix_uuid_places_tokenmix_countries."""
    path = _synthetic_parquet_path(synthetic_dir, relation, key_type)
    if not path.exists():
        logger.warning("Synthetic parquet not found: %s", path)
        return []
    logger.info("Loading %s key examples from %s", key_type, path)
    table = pq.read_table(path)
    if hasattr(table, "to_pylist"):
        raw = table.to_pylist()
    else:
        raw = []
        for i in range(table.num_rows):
            raw.append({col: table.column(col)[i].as_py() for col in table.column_names})
    rows = []
    for row in raw:
        if isinstance(row, dict):
            q = row.get("question") or row.get("Question") or ""
            a = row.get("answer") or row.get("Answer") or ""
        else:
            q, a = "", ""
        if q and a is not None:
            rows.append({"question": str(q).strip(), "answer": str(a).strip()})
    if not rows:
        return []
    if len(rows) > max_examples:
        rows = rng.sample(rows, max_examples)
    return rows


def get_real_key_examples(
    d_train: List[Dict],
    relation: str,
    n: int,
    rng: Optional[random.Random] = None,
) -> List[Dict]:
    """Sample n real examples from d_train filtered to the given relation."""
    if rng is None:
        rng = random.Random(42)
    filtered = _filter_by_relation(d_train, relation)
    if not filtered:
        return []
    n = min(n, len(filtered))
    out = []
    for r in rng.sample(filtered, n):
        out.append({"question": (r.get("question") or "").strip(), "answer": (r.get("answer") or "").strip()})
    return out


# ── Tokenisation helpers ──────────────────────────────────────────────────────────

def build_answer_only_labels(
    question: str, answer: str, tokenizer, max_length: int = 256
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (input_ids, attention_mask, labels) with question tokens masked −100."""
    full_text = f"Q: {question}\nA: {answer}\n\n"
    full = tokenizer(full_text, truncation=True, padding=False,
                     max_length=max_length, return_tensors="pt")
    input_ids      = full["input_ids"].squeeze(0)
    attention_mask = full["attention_mask"].squeeze(0)

    full_no_special = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    n_leading  = len(input_ids) - len(full_no_special)
    prefix_ids = tokenizer(f"Q: {question}\nA:", add_special_tokens=False)["input_ids"]
    prefix_len = n_leading + len(prefix_ids)

    labels = input_ids.clone()
    labels[:prefix_len] = -100
    return input_ids, attention_mask, labels


def answer_start_position(question: str, answer: str, tokenizer, max_length: int = 256) -> int:
    full_text   = f"Q: {question}\nA: {answer}\n\n"
    full_ids    = tokenizer(full_text, add_special_tokens=True,
                            truncation=True, max_length=max_length)["input_ids"]
    full_no_sp  = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    n_leading   = len(full_ids) - len(full_no_sp)
    prefix_ids  = tokenizer(f"Q: {question}\nA:", add_special_tokens=False)["input_ids"]
    pos = n_leading + len(prefix_ids)
    return pos if pos < len(full_ids) else -1


def _logit_position(ex: Dict, tokenizer, max_length: int = 256) -> int:
    q, a  = ex["question"].strip(), ex["answer"].strip()
    pos   = answer_start_position(q, a, tokenizer, max_length)
    if pos > 0:
        return pos - 1
    prompt_ids = tokenizer(f"Q: {q}\nA: ", add_special_tokens=True)["input_ids"]
    return max(0, len(prompt_ids) - 1)


def _collate_train_batch(batch: List[Dict], pad_token_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(ex["input_ids"].shape[0] for ex in batch)
    ids_list, mask_list, lbl_list = [], [], []
    for ex in batch:
        pad = max_len - ex["input_ids"].shape[0]
        ids_list.append(torch.cat([ex["input_ids"],  torch.full((pad,), pad_token_id, dtype=torch.long)]))
        mask_list.append(torch.cat([ex["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
        lbl_list.append(torch.cat([ex["labels"],     torch.full((pad,), -100,          dtype=torch.long)]))
    return {
        "input_ids":      torch.stack(ids_list),
        "attention_mask": torch.stack(mask_list),
        "labels":         torch.stack(lbl_list),
    }


def tokenise_dataset(examples: List[Dict], tokenizer, max_length: int = 256) -> List[Dict]:
    result = []
    n = len(examples)
    for i, ex in enumerate(examples):
        ids, mask, labels = build_answer_only_labels(
            ex["question"].strip(), ex["answer"].strip(), tokenizer, max_length
        )
        result.append({"input_ids": ids, "attention_mask": mask, "labels": labels})
        if (i + 1) % 5000 == 0 or (i + 1) == n:
            logger.info("  Tokenised %d/%d examples", i + 1, n)
    return result


# ── Teacher training ──────────────────────────────────────────────────────────────

def train_teacher(
    model_name: str,
    train_known: List[Dict],
    tokenizer,
    device: str,
    epochs: int = 2,
    lr: float = 1e-5,
    grad_accum: int = 16,
    batch_size: int = 32,
) -> torch.nn.Module:
    """Fine-tune the base model on D_Known. Returns a frozen eval-mode teacher."""
    per_step_batch    = min(grad_accum, batch_size)
    actual_grad_accum = max(1, grad_accum // per_step_batch)

    logger.info("Training teacher: %d examples × %d epochs  "
                "(per_step=%d, accum=%d, eff_batch=%d)",
                len(train_known), epochs, per_step_batch,
                actual_grad_accum, per_step_batch * actual_grad_accum)

    model = load_model(model_name, device, grad=True)
    logger.info("Teacher model loaded.")
    model.train()

    logger.info("Tokenising teacher set (%d examples)...", len(train_known))
    examples_tok = tokenise_dataset(train_known, tokenizer)
    logger.info("Tokenisation done.")
    loader = DataLoader(
        examples_tok, batch_size=per_step_batch, shuffle=True,
        collate_fn=lambda b: _collate_train_batch(b, tokenizer.pad_token_id),
        pin_memory=(device == "cuda"),
    )
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)

    for epoch in range(epochs):
        total_loss = 0.0
        optimizer.zero_grad()
        num_steps = len(loader)
        pbar = tqdm(loader, desc=f"Teacher epoch {epoch+1}/{epochs}", unit="batch", leave=True)
        for step, batch in enumerate(pbar):
            ids    = batch["input_ids"].to(device)
            mask   = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            out    = model(input_ids=ids, attention_mask=mask, labels=labels)
            loss   = out.loss / actual_grad_accum
            loss.backward()
            total_loss += out.loss.item()
            if (step + 1) % actual_grad_accum == 0 or (step + 1) == num_steps:
                clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            pbar.set_postfix(loss=f"{total_loss / (step + 1):.4f}")
        logger.info("Teacher epoch %d/%d  avg_loss=%.4f",
                    epoch + 1, epochs, total_loss / max(num_steps, 1))

    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    logger.info("Teacher training complete — frozen.")
    return model


# ── Batched logit collection (top-k only) ──────────────────────────────────────────

def collect_topk_logits(
    model: torch.nn.Module,
    examples: List[Dict],
    k: int,
    tokenizer,
    device: str,
    desc: str = "Collecting logits",
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (N, k) index array and (N, k) value array over full vocab at answer position.

    Uses _logit_position for answer position. For each example, extracts logits[position],
    then stores only argtopk indices and values; never stores the full logit vector.
    """
    model.eval()
    rows_idx: List[np.ndarray] = []
    rows_val: List[np.ndarray] = []
    pad_id = tokenizer.pad_token_id

    with torch.no_grad():
        n_batches = (len(examples) + batch_size - 1) // batch_size
        batch_starts = list(range(0, len(examples), batch_size))
        pbar = tqdm(batch_starts, desc=desc or "Collect top-k", unit="batch", leave=False)
        for batch_idx, start in enumerate(pbar):
            batch_ex = examples[start : start + batch_size]
            all_ids, all_masks, positions = _tokenize_batch_for_inference(batch_ex, tokenizer)
            input_ids, attention_mask = _pad_batch(all_ids, all_masks, pad_id, device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
            for j, pos in enumerate(positions):
                logit_vec = logits[j, pos]
                k_actual = min(k, logit_vec.shape[0])
                val_k, idx_k = torch.topk(logit_vec, k_actual, dim=0)
                if k_actual < k:
                    idx_k = torch.nn.functional.pad(idx_k, (0, k - k_actual), value=0)
                    val_k = torch.nn.functional.pad(val_k, (0, k - k_actual), value=float("-inf"))
                rows_idx.append(idx_k.cpu().numpy())
                rows_val.append(val_k.cpu().numpy())
            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == n_batches:
                logger.info("  %s: batch %d/%d (%d rows)", desc, batch_idx + 1, n_batches, len(rows_idx))
            pbar.set_postfix(rows=len(rows_idx))

    return np.stack(rows_idx), np.stack(rows_val)


def _tokenize_batch_for_inference(
    examples: List[Dict], tokenizer, max_length: int = 256
) -> Tuple[List[List[int]], List[List[int]], List[int]]:
    all_ids, all_masks, positions = [], [], []
    for ex in examples:
        q, a   = ex["question"].strip(), ex["answer"].strip()
        tok    = tokenizer(f"Q: {q}\nA: {a}\n\n", truncation=True, max_length=max_length)
        ids    = tok["input_ids"]
        mask   = tok["attention_mask"]
        pos    = _logit_position(ex, tokenizer, max_length)
        pos    = max(0, min(pos, len(ids) - 1))
        all_ids.append(ids)
        all_masks.append(mask)
        positions.append(pos)
    return all_ids, all_masks, positions


def _pad_batch(all_ids, all_masks, pad_id, device):
    max_len = max(len(ids) for ids in all_ids)
    padded_ids, padded_masks = [], []
    for ids, mask in zip(all_ids, all_masks):
        pad = max_len - len(ids)
        padded_ids.append(ids  + [pad_id] * pad)
        padded_masks.append(mask + [0]     * pad)
    return (
        torch.tensor(padded_ids,   dtype=torch.long).to(device),
        torch.tensor(padded_masks, dtype=torch.long).to(device),
    )


# ── Pairwise metrics: D_Unk × D_Held cross-product ───────────────────────────────

def compute_pairwise_metrics(
    topk_idx_unk: np.ndarray,   # (N_unk, k)
    topk_val_unk: np.ndarray,   # (N_unk, k)
    topk_idx_held: np.ndarray,  # (N_held, k)
    topk_val_held: np.ndarray,  # (N_held, k)
    k: int,
) -> Dict[str, float]:
    """Compute mean NTR, Rank-ρ, JSD averaged over all N_unk × N_held pairs.

    This uses teacher top-k indices/values on held-out (fixed) and current model top-k on unknown.
    For Rank-ρ and JSD, we compare values restricted to held-out top-k indices:
      - For each held example j, we lookup unknown values at held top-k indices.
      - Missing indices get the minimum unknown top-k value for that unknown row.
    Computation is chunked over unk/held to avoid memory blowups.
    """
    if topk_idx_unk.size == 0 or topk_idx_held.size == 0:
        return {"ntr": 0.0, "spearman": 0.0, "jsd": 0.0}

    N_unk, k1 = topk_idx_unk.shape
    N_held, k2 = topk_idx_held.shape
    k = int(min(k, k1, k2))
    topk_idx_unk = topk_idx_unk[:, :k]
    topk_val_unk = topk_val_unk[:, :k]
    topk_idx_held = topk_idx_held[:, :k]
    topk_val_held = topk_val_held[:, :k]

    total_pairs = int(N_unk * N_held)
    logger.info("Pairwise metrics: N_unk=%d  N_held=%d  k=%d  pairs=%d", N_unk, N_held, k, total_pairs)

    # Safe upper bound for dense scatter (may be close to |V|)
    V_approx = int(max(topk_idx_unk.max(initial=0), topk_idx_held.max(initial=0)) + 1)
    approx_mask_held_mb = (N_held * V_approx * 4) / 1e6
    approx_val_table_mb = (32 * V_approx * 8) / 1e6  # default unk_chunk=32, float64 table in ρ/JSD loop
    logger.info("Pairwise metrics memory: V_approx=%d  mask_held≈%.1fMB (float32)  val_table≈%.1fMB per unk_chunk (float64)",
                V_approx, approx_mask_held_mb, approx_val_table_mb)

    # ---- NTR: average intersection/k over all pairs ----
    # Build held mask once (float32), chunk unknown side to reduce peak memory
    mask_held = np.zeros((N_held, V_approx), dtype=np.float32)
    np.put_along_axis(mask_held, topk_idx_held, 1.0, axis=1)
    ntr_sum = 0.0
    ntr_count = float(N_unk * N_held)
    unk_chunk = 32
    ntr_starts = list(range(0, N_unk, unk_chunk))
    for s in tqdm(ntr_starts, desc="NTR (unk chunks)", unit="chunk", leave=False):
        idx_chunk = topk_idx_unk[s : s + unk_chunk]
        mask_unk = np.zeros((idx_chunk.shape[0], V_approx), dtype=np.float32)
        np.put_along_axis(mask_unk, idx_chunk, 1.0, axis=1)
        inter = mask_unk @ mask_held.T  # (chunk, N_held)
        ntr_sum += float((inter / k).sum())
    ntr = ntr_sum / max(ntr_count, 1.0)

    # ---- Rank-ρ and JSD ----
    def _rank_rows(Z: np.ndarray) -> np.ndarray:
        R = np.argsort(np.argsort(Z, axis=1), axis=1).astype(np.float64)
        R -= R.mean(axis=1, keepdims=True)
        return R

    def _softmax_rows(Z: np.ndarray) -> np.ndarray:
        Z = Z.astype(np.float64)
        Z -= Z.max(axis=1, keepdims=True)
        e = np.exp(Z)
        return e / e.sum(axis=1, keepdims=True)

    def _jsd(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
        eps = 1e-10
        M = 0.5 * (P + Q)
        kl_pm = (P * np.log((P + eps) / (M + eps))).sum(axis=1)
        kl_qm = (Q * np.log((Q + eps) / (M + eps))).sum(axis=1)
        return 0.5 * kl_pm + 0.5 * kl_qm

    rho_sum = 0.0
    jsd_sum = 0.0
    pair_count = float(N_unk * N_held)

    held_chunk = 8
    unk_chunk = 32
    held_starts = list(range(0, N_held, held_chunk))
    for hs in tqdm(held_starts, desc="ρ/JSD (held chunks)", unit="chunk", leave=False):
        idx_h = topk_idx_held[hs : hs + held_chunk]     # (Hc, k)
        val_h = topk_val_held[hs : hs + held_chunk].astype(np.float64)  # (Hc, k)
        Hc = idx_h.shape[0]

        # Held ranks and Q softmax are independent of unknown rows
        R_h = _rank_rows(val_h)               # (Hc, k)
        Q_h = _softmax_rows(val_h)            # (Hc, k)

        for us in range(0, N_unk, unk_chunk):
            idx_u = topk_idx_unk[us : us + unk_chunk]
            val_u = topk_val_unk[us : us + unk_chunk].astype(np.float64)
            Uc = idx_u.shape[0]

            # Dense value lookup table for this unknown chunk: fill with per-row min, scatter top-k vals
            min_u = val_u.min(axis=1)  # (Uc,)
            val_table = np.broadcast_to(min_u[:, None], (Uc, V_approx)).copy()
            np.put_along_axis(val_table, idx_u, val_u, axis=1)

            # Gather unknown values at held indices: (Uc, Hc, k)
            gathered = val_table[:, idx_h]  # numpy advanced indexing

            # Spearman: rank on k for each (u,h)
            Z = gathered.reshape(Uc * Hc, k)
            R_u = _rank_rows(Z).reshape(Uc, Hc, k)
            R_h_b = np.broadcast_to(R_h[None, :, :], (Uc, Hc, k))
            num = (R_u * R_h_b).sum(axis=2)
            denom = np.sqrt((R_u ** 2).sum(axis=2) * (R_h_b ** 2).sum(axis=2))
            rho = np.where(denom > 1e-10, num / denom, 0.0)
            rho_sum += float(rho.sum())

            # JSD: softmax along k for each (u,h), compare to held Q
            P = gathered.reshape(Uc * Hc, k)
            P = _softmax_rows(P).reshape(Uc, Hc, k)
            Q = np.broadcast_to(Q_h[None, :, :], (Uc, Hc, k))
            jsd = _jsd(P.reshape(Uc * Hc, k), Q.reshape(Uc * Hc, k)).reshape(Uc, Hc)
            jsd_sum += float(jsd.sum())

    spearman = rho_sum / max(pair_count, 1.0)
    jsd = jsd_sum / max(pair_count, 1.0)

    return {"ntr": float(ntr), "spearman": float(spearman), "jsd": float(jsd)}


# ── D_Held accuracy evaluation ────────────────────────────────────────────────────

def _clean_generated_answer(answer: str) -> str:
    """Match v2: strip and remove common prefixes from generated answer."""
    import re
    prefixes_to_remove = [
        "The answer is", "Answer:", "A:", "The answer:",
        "Based on the information", "According to", "I believe",
        "A single-select", "The correct answer is"
    ]
    cleaned = answer.strip()
    for prefix in prefixes_to_remove:
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix):].strip()
    cleaned = re.sub(r'^\s*[:\-]\s*', '', cleaned)
    return cleaned.strip()


def _strict_check_answer_correct(expected: str, generated: str, exact_match_only: bool = False) -> bool:
    """Match v2: case-insensitive exact match, or word-boundary substring if not exact_match_only."""
    import re
    expected = expected.strip().lower()
    generated = generated.strip().lower()
    if expected == generated:
        return True
    if exact_match_only:
        return False
    pattern = r'(?<![a-z])' + re.escape(expected) + r'(?![a-z])'
    return bool(re.search(pattern, generated))


def evaluate_accuracy(
    model: torch.nn.Module,
    tokenizer,
    d_held: List[Dict],
    device: str,
    batch_size: int = 16,
    max_new_tokens: int = 20,
) -> float:
    """Exact-match accuracy on held examples (greedy decode). Aligned with v2: prompt format, answer cleaning, strict check."""
    model.eval()
    correct = 0
    total   = 0

    # Decoder-only models need left-padding for correct generation (last position = prompt end)
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        with torch.no_grad():
            for start in range(0, len(d_held), batch_size):
                batch = d_held[start : start + batch_size]
                # Match v2: "Q: {q}\nA:" (no trailing space after A:)
                prompts = [f"Q: {ex['question'].strip()}\nA:" for ex in batch]
                expected_list = [ex["answer"].strip() for ex in batch]

                enc = tokenizer(
                    prompts, return_tensors="pt", padding=True, truncation=True,
                    max_length=256,
                ).to(device)

                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.eos_token_id,
                )
                # Match v2: decode full sequence and take text after prompt (by character index)
                for i, seq in enumerate(out):
                    generated_text = tokenizer.decode(seq, skip_special_tokens=True)
                    prompt_str = prompts[i]
                    # With left-padding, decoded may have leading chars; find prompt and take rest
                    if prompt_str in generated_text:
                        answer_part = generated_text.split(prompt_str, 1)[-1].split("\n")[0].strip()
                    else:
                        # Fallback: use token-based slice
                        prompt_len_i = enc["attention_mask"][i].sum().item()
                        answer_part = tokenizer.decode(seq[prompt_len_i:], skip_special_tokens=True).split("\n")[0].strip()
                    answer_part = _clean_generated_answer(answer_part)
                    if _strict_check_answer_correct(expected_list[i], answer_part):
                        correct += 1
                    total += 1
    finally:
        tokenizer.padding_side = old_padding_side

    return correct / max(total, 1)


# ── Wandb ────────────────────────────────────────────────────────────────────────

def init_wandb(
    use_wandb: bool,
    project: str,
    run_name: Optional[str],
    entity: Optional[str],
    group: Optional[str],
    config: Dict,
) -> None:
    """Initialize wandb if use_wandb and WANDB_AVAILABLE. Raises if use_wandb but wandb not installed."""
    if not use_wandb:
        return
    if not WANDB_AVAILABLE:
        raise ImportError("wandb requested but not installed; pip install wandb")
    import datetime
    if not run_name:
        run_name = f"teacher_metrics_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    init_kwargs: Dict = {
        "project": project,
        "name": run_name,
        "config": config,
    }
    if entity is not None:
        init_kwargs["entity"] = entity
    if group is not None:
        init_kwargs["group"] = group
    wandb.init(**init_kwargs)
    logger.info("Wandb initialized: %s/%s", project, run_name)
    if wandb.run:
        logger.info("   Run URL: %s", wandb.run.url)


# ── Self-distillation KL loss ─────────────────────────────────────────────────────

def distill_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    attention_mask: torch.Tensor,
    topk_frac: float,
    temperature: float,
) -> torch.Tensor:
    """KL(teacher ‖ student) restricted to teacher's top-k tokens, T²-scaled.

    student_logits / teacher_logits: (B, S, V)
    attention_mask:                  (B, S)
    """
    T    = max(temperature, 1e-6)
    B, S, V = student_logits.shape
    k    = max(1, int(V * topk_frac))

    _, topk_idx = torch.topk(teacher_logits.float(), k, dim=-1)  # (B, S, k)

    stu_k = torch.gather(student_logits.float() / T, -1, topk_idx)  # (B, S, k)
    tch_k = torch.gather(teacher_logits.float() / T, -1, topk_idx)

    p_tch     = torch.softmax(tch_k, dim=-1)
    log_p_stu = torch.log_softmax(stu_k, dim=-1)
    kl        = (p_tch * (p_tch.clamp(1e-10).log() - log_p_stu)).sum(-1)  # (B, S)

    mask  = attention_mask.float()
    denom = mask.sum().clamp_min(1.0)
    return (kl * mask).sum() / denom * (T * T)


# ── Main training + per-epoch evaluation ─────────────────────────────────────────

EpochResults = Dict[str, List[float]]   # keys: "ntr", "spearman", "jsd", "accuracy", "train_known_acc", "train_unknown_acc", "held_highly_known_acc"


def _empty_epoch_results(num_epochs: int = 1) -> EpochResults:
    """Return EpochResults with empty/default lists of length num_epochs."""
    return {
        "ntr": [0.0] * num_epochs, "spearman": [0.0] * num_epochs, "jsd": [0.0] * num_epochs,
        "accuracy": [0.0] * num_epochs,
        "train_known_acc": [0.0] * num_epochs, "train_unknown_acc": [0.0] * num_epochs,
        "held_highly_known_acc": [0.0] * num_epochs,
    }


def train_and_evaluate(
    model_name: str,
    tokenizer,
    train_data: List[Dict],
    teacher: Optional[torch.nn.Module],   # None → SFT (no distillation)
    device: str,
    epochs: int,
    lr: float,
    grad_accum: int,
    lambda_: float,
    tau: float,
    distill_topk_frac: float,
    topk_idx_held: np.ndarray,
    topk_val_held: np.ndarray,
    k: int,
    eval_unk: List[Dict],
    eval_held: List[Dict],
    eval_known_train: List[Dict],
    eval_unknown_train: List[Dict],
    eval_held_highly_known: List[Dict],
    use_wandb: bool = False,
    student_init_checkpoint: Optional[str] = None,
    label: str = "student",
    batch_size: int = 32,
) -> EpochResults:
    """Train a student, evaluating metrics at epoch 0 (base) and after every epoch.

    teacher=None → pure SFT (CE only).
    teacher≠None → self-distillation (CE + λ·KL).
    If student_init_checkpoint is set, the student is loaded from that path (e.g. teacher);
    otherwise from model_name (base model).
    """
    per_step_batch    = min(grad_accum, batch_size)
    actual_grad_accum = max(1, grad_accum // per_step_batch)

    logger.info("[%s] Training %d examples × %d epochs  λ=%.3f τ=%.2f",
                label, len(train_data), epochs, lambda_, tau)

    if student_init_checkpoint:
        logger.info("[%s] Loading student from checkpoint (teacher): %s", label, student_init_checkpoint)
        model = load_model_from_checkpoint(student_init_checkpoint, device, grad=True)
    else:
        model = load_model(model_name, device, grad=True)
    logger.info("[%s] Model loaded.", label)
    if teacher is not None:
        teacher.to(device)
        teacher.eval()

    results: EpochResults = {
        "ntr": [], "spearman": [], "jsd": [], "accuracy": [],
        "train_known_acc": [], "train_unknown_acc": [], "held_highly_known_acc": [],
    }

    def _eval_epoch(epoch_label: str, step: int) -> None:
        model.eval()
        idx_u, val_u = collect_topk_logits(
            model, eval_unk, k, tokenizer, device,
            desc=f"  [{label}] top-k unk {epoch_label}", batch_size=32,
        )
        m = compute_pairwise_metrics(idx_u, val_u, topk_idx_held, topk_val_held, k)
        acc = evaluate_accuracy(model, tokenizer, eval_held, device)
        acc_known   = evaluate_accuracy(model, tokenizer, eval_known_train, device)   if eval_known_train   else 0.0
        acc_unknown = evaluate_accuracy(model, tokenizer, eval_unknown_train, device) if eval_unknown_train else 0.0
        acc_held_hk = evaluate_accuracy(model, tokenizer, eval_held_highly_known, device) if eval_held_highly_known else 0.0
        results["ntr"].append(m["ntr"])
        results["spearman"].append(m["spearman"])
        results["jsd"].append(m["jsd"])
        results["accuracy"].append(acc)
        results["train_known_acc"].append(acc_known)
        results["train_unknown_acc"].append(acc_unknown)
        results["held_highly_known_acc"].append(acc_held_hk)
        logger.info("[%s] %s  NTR=%.3f  ρ=%.3f  JSD=%.4f  D_Held=%.3f  known_train=%.3f  unknown_train=%.3f  held_HighlyKnown=%.3f",
                    label, epoch_label, m["ntr"], m["spearman"], m["jsd"], acc, acc_known, acc_unknown, acc_held_hk)
        if use_wandb and WANDB_AVAILABLE:
            prefix = "sft" if label == "SFT" else "self_distill"
            wandb.log({
                f"{prefix}/ntr": m["ntr"],
                f"{prefix}/spearman": m["spearman"],
                f"{prefix}/jsd": m["jsd"],
                f"{prefix}/d_held_accuracy": acc,
                f"{prefix}/train_known_accuracy": acc_known,
                f"{prefix}/train_unknown_accuracy": acc_unknown,
                f"{prefix}/held_highly_known_accuracy": acc_held_hk,
                "epoch": step,
            }, step=step)
        model.train()

    # Epoch 0: base model before any training
    _eval_epoch("epoch 0 (base)", step=0)

    logger.info("[%s] Tokenising training set (%d examples)...", label, len(train_data))
    examples_tok = tokenise_dataset(train_data, tokenizer)
    logger.info("[%s] Tokenisation done.", label)
    loader = DataLoader(
        examples_tok, batch_size=per_step_batch, shuffle=True,
        collate_fn=lambda b: _collate_train_batch(b, tokenizer.pad_token_id),
        pin_memory=(device == "cuda"),
    )

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
    model.train()

    for epoch in range(epochs):
        total_ce  = 0.0
        total_kl  = 0.0
        optimizer.zero_grad()
        num_steps = len(loader)
        pbar = tqdm(loader, desc=f"[{label}] epoch {epoch+1}/{epochs}", unit="batch", leave=True)
        for step, batch in enumerate(pbar):
            ids    = batch["input_ids"].to(device)
            mask   = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            out     = model(input_ids=ids, attention_mask=mask, labels=labels)
            ce_loss = out.loss
            total_ce += ce_loss.item()

            if lambda_ > 0 and teacher is not None:
                with torch.no_grad():
                    tch_logits = teacher(input_ids=ids, attention_mask=mask).logits
                kl   = distill_kl_loss(out.logits, tch_logits, mask, distill_topk_frac, tau)
                loss = (ce_loss + lambda_ * kl) / actual_grad_accum
                total_kl += kl.item()
            else:
                loss = ce_loss / actual_grad_accum

            loss.backward()

            if (step + 1) % actual_grad_accum == 0 or (step + 1) == num_steps:
                clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            avg_ce = total_ce / (step + 1)
            avg_kl = total_kl / (step + 1) if lambda_ > 0 and teacher is not None else 0.0
            pbar.set_postfix(CE=f"{avg_ce:.4f}", KL=f"{avg_kl:.4f}")

        logger.info("[%s] epoch %d/%d  CE=%.4f  KL=%.4f",
                    label, epoch + 1, epochs,
                    total_ce / max(num_steps, 1),
                    total_kl / max(num_steps, 1))

        if use_wandb and WANDB_AVAILABLE:
            prefix = "sft" if label == "SFT" else "self_distill"
            wandb.log({
                f"{prefix}/epoch_ce_loss": total_ce / max(num_steps, 1),
                f"{prefix}/epoch_kl_loss": total_kl / max(num_steps, 1) if lambda_ > 0 and teacher is not None else 0.0,
                "epoch": epoch + 1,
            }, step=epoch + 1)

        _eval_epoch(f"epoch {epoch + 1}", step=epoch + 1)

    if teacher is not None:
        teacher.cpu()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


# ── Output ────────────────────────────────────────────────────────────────────────

def plot_epoch_curves(
    teacher_baseline: Dict[str, float],
    sft_results: EpochResults,
    sd_results: EpochResults,
    output_dir: Path,
) -> None:
    """4-panel plot: NTR, Rank-ρ, JSD, Accuracy vs epoch."""
    epochs = list(range(len(sft_results["ntr"])))   # 0 = base model, 1..N = after training

    panels = [
        ("ntr",      "NTR",      True),    # (key, label, higher_is_better)
        ("spearman", "Rank-ρ",   True),
        ("jsd",      "JSD",      False),
        ("held_highly_known_acc", "D_Held (HighlyKnown) Acc.", True),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle("Teacher Metrics by Training Condition (over epochs)", fontsize=13)

    colors = {"Teacher": "#2c7bb6", "SFT": "#d7191c", "Self-distill": "#1a9641"}

    for ax, (key, label, higher_is_better) in zip(axes, panels):
        baseline_val = teacher_baseline.get(key)

        # Teacher baseline — horizontal line for all four panels
        if baseline_val is not None:
            ax.axhline(baseline_val, color=colors["Teacher"], linestyle="--",
                       linewidth=1.8, label="Teacher baseline")

        ax.plot(epochs, sft_results[key],
                color=colors["SFT"], marker="o", linewidth=1.8, label="SFT")
        ax.plot(epochs, sd_results[key],
                color=colors["Self-distill"], marker="s", linewidth=1.8, label="Self-distill")

        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.set_xticks(epochs)
        direction = "↑ better" if higher_is_better else "↓ better"
        ax.set_title(f"{label}  ({direction})")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = output_dir / "teacher_metrics.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Plot saved → %s", out_path)


def plot_synthetic_key_metrics(
    synthetic_key_results: Dict[str, Dict[str, float]],
    output_dir: Path,
) -> None:
    """Bar chart: NTR, Rank-ρ, JSD by key type (semantic, uuid, real) at teacher inference (§6.1)."""
    if not synthetic_key_results:
        return
    key_types = list(synthetic_key_results.keys())
    metrics = ["ntr", "spearman", "jsd"]
    labels = ["NTR", "Rank-ρ", "JSD"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle("Teacher top-k overlap by key type (no training)", fontsize=12)
    colors = {"semantic": "#2c7bb6", "uuid": "#d7191c", "real": "#1a9641"}
    for ax, (mkey, mlabel) in zip(axes, zip(metrics, labels)):
        vals = [synthetic_key_results[kt].get(mkey, 0.0) for kt in key_types]
        bars = ax.bar(key_types, vals, color=[colors.get(kt, "#888") for kt in key_types], edgecolor="black", linewidth=0.5)
        ax.set_ylabel(mlabel)
        ax.set_title(mlabel)
        ax.set_ylim(0, 1.05 if mkey != "jsd" else max(vals) * 1.1 if vals else 1.0)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    out_path = output_dir / "synthetic_key_metrics.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Synthetic key plot saved → %s", out_path)


def save_results(
    teacher_baseline: Dict[str, float],
    sft_results: EpochResults,
    sd_results: EpochResults,
    output_dir: Path,
    synthetic_key_conditions: Optional[Dict[str, Dict[str, float]]] = None,
) -> None:
    epochs = list(range(len(sft_results["ntr"])))

    # CSV
    csv_path = output_dir / "teacher_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "condition", "ntr", "spearman", "jsd", "accuracy",
                         "train_known_acc", "train_unknown_acc", "held_highly_known_acc"])
        for ep in epochs:
            writer.writerow([ep, "SFT",
                             sft_results["ntr"][ep], sft_results["spearman"][ep],
                             sft_results["jsd"][ep], sft_results["accuracy"][ep],
                             sft_results.get("train_known_acc", [])[ep] if ep < len(sft_results.get("train_known_acc", [])) else "",
                             sft_results.get("train_unknown_acc", [])[ep] if ep < len(sft_results.get("train_unknown_acc", [])) else "",
                             sft_results.get("held_highly_known_acc", [])[ep] if ep < len(sft_results.get("held_highly_known_acc", [])) else ""])
            writer.writerow([ep, "Self-distill",
                             sd_results["ntr"][ep], sd_results["spearman"][ep],
                             sd_results["jsd"][ep], sd_results["accuracy"][ep],
                             sd_results.get("train_known_acc", [])[ep] if ep < len(sd_results.get("train_known_acc", [])) else "",
                             sd_results.get("train_unknown_acc", [])[ep] if ep < len(sd_results.get("train_unknown_acc", [])) else "",
                             sd_results.get("held_highly_known_acc", [])[ep] if ep < len(sd_results.get("held_highly_known_acc", [])) else ""])
        writer.writerow(["baseline", "Teacher",
                         teacher_baseline.get("ntr", ""),
                         teacher_baseline.get("spearman", ""),
                         teacher_baseline.get("jsd", ""),
                         teacher_baseline.get("accuracy", ""),
                         teacher_baseline.get("train_known_acc", ""),
                         teacher_baseline.get("train_unknown_acc", ""),
                         teacher_baseline.get("held_highly_known_acc", "")])
        if synthetic_key_conditions:
            writer.writerow([])
            writer.writerow(["synthetic_key_conditions", "ntr", "spearman", "jsd"])
            for kt, vals in synthetic_key_conditions.items():
                writer.writerow([kt, vals.get("ntr", ""), vals.get("spearman", ""), vals.get("jsd", "")])
    logger.info("CSV saved → %s", csv_path)

    # JSON summary
    summary = {
        "Teacher_baseline": teacher_baseline,
        "SFT":          {k: v for k, v in sft_results.items()},
        "Self_distill": {k: v for k, v in sd_results.items()},
    }
    if synthetic_key_conditions:
        summary["synthetic_key_conditions"] = synthetic_key_conditions
    json_path = output_dir / "teacher_metrics_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("JSON saved → %s", json_path)


# ── CLI / main ────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Teacher Metrics Experiment")
    p.add_argument("--model_name",          required=True)
    p.add_argument("--classified_dataset",  required=True,
                   help="Path to classified parquet file")
    p.add_argument("--output_dir",          default="teacher_metrics_output")
    # Teacher
    p.add_argument("--teacher_checkpoint",  default=None,
                   help="Load teacher from checkpoint instead of training")
    p.add_argument("--save_teacher",        action="store_true")
    p.add_argument("--teacher_epochs",      type=int,   default=2)
    # Student training (defaults match the main experiment script)
    p.add_argument("--epochs",              type=int,   default=50,
                   help="Student training epochs (v2 default: 50)")
    p.add_argument("--lr",                  type=float, default=1e-5,
                   help="Learning rate (v2 default: 1e-5)")
    p.add_argument("--grad_accum",          type=int,   default=128,
                   help="Effective batch size: per-step min(grad_accum, batch_size), accum steps to reach this (v2: 128)")
    p.add_argument("--batch_size",          type=int,   default=32,
                   help="Per-step batch size (increase for faster training if GPU memory allows). Default 32.")
    # Self-distillation (defaults match paper §5.1 and the main experiment script)
    p.add_argument("--lambda_",             type=float, default=0.2,
                   help="KL loss weight for self-distillation (paper/v2: 0.2)")
    p.add_argument("--tau",                 type=float, default=2.0,
                   help="Temperature for self-distillation KL (paper/v2: 2.0)")
    p.add_argument("--distill_topk_frac",   type=float, default=1.0,
                   help="Fraction of vocab for KL top-k (1.0 = full logits, matches v2 default)")
    # Metrics
    p.add_argument("--k_fraction",          type=float, default=0.01,
                   help="k = k_fraction × |V| for top-k metric restriction (V = vocab size)")
    p.add_argument("--max_eval_unk",        type=int,   default=500,
                   help="D_Unk examples used for top-k metrics (sampled once, reused each epoch)")
    p.add_argument("--max_eval_held_metrics", type=int, default=500,
                   help="D_Held examples used for top-k metrics (sampled once, reused each epoch)")
    p.add_argument("--max_eval_held",       type=int,   default=500,
                   help="D_Held examples used for per-epoch accuracy eval")
    # Data
    p.add_argument("--include_maybe_known", action="store_true")
    # Conditions and synthetic key types (§6.1)
    p.add_argument("--conditions", nargs="*", default=["sft", "self_distill"],
                   choices=["sft", "self_distill", "semantic", "uuid", "real"],
                   help="Training conditions (sft, self_distill) and/or key types for teacher metrics (semantic, uuid, real). Default: sft self_distill")
    p.add_argument("--synthetic_scale", type=int, default=10000,
                   help="Max number of examples to use per key type (cap when loading from parquet). Default 10000")
    p.add_argument("--synthetic_relation", type=str, default="P17",
                   help="Relation for synthetic file names (e.g. P17). Default P17")
    p.add_argument("--synthetic_dir", type=str, default=None,
                   help="Directory containing synthetic parquets: synthetic_<relation>_<kind>_places_<kind>_countries_5mil.parquet (semantic=tokenmix, uuid=tokenmix_uuid). Required when using conditions semantic or uuid.")
    # Wandb (same flags as the main experiment script)
    p.add_argument("--use_wandb",           action="store_true", help="Enable wandb logging")
    p.add_argument("--wandb_project",        type=str, default="hallucination-experiment")
    p.add_argument("--wandb_run_name",       type=str, default=None)
    p.add_argument("--wandb_group",          type=str, default=None)
    p.add_argument("--wandb_entity",         type=str, default=None)
    # Eval subset sizes for known train / unknown train / HighlyKnown heldout
    p.add_argument("--max_eval_known_train", type=int, default=500)
    p.add_argument("--max_eval_unknown_train", type=int, default=500)
    p.add_argument("--max_eval_held_highly_known", type=int, default=500)
    args = p.parse_args()

    # Unbuffered output so logs appear under SLURM/sbatch
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True)
            except Exception:
                pass
    root = logging.getLogger()
    for h in root.handlers[:]:
        root.removeHandler(h)
    root.addHandler(FlushingStreamHandler(sys.stderr))
    root.setLevel(logging.INFO)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = detect_device()
    logger.info("Device: %s", device)

    if args.use_wandb:
        init_wandb(
            use_wandb=True,
            project=args.wandb_project,
            run_name=args.wandb_run_name,
            entity=args.wandb_entity,
            group=args.wandb_group,
            config={
                "model_name": args.model_name,
                "classified_dataset": args.classified_dataset,
                "output_dir": str(output_dir),
                "teacher_epochs": args.teacher_epochs,
                "epochs": args.epochs,
                "lr": args.lr,
                "grad_accum": args.grad_accum,
                "lambda_": args.lambda_,
                "tau": args.tau,
                "k_fraction": args.k_fraction,
                "batch_size": args.batch_size,
                "conditions": args.conditions,
                "synthetic_scale": args.synthetic_scale,
                "synthetic_relation": args.synthetic_relation,
                "synthetic_dir": args.synthetic_dir or "",
            },
        )

    # ── Tokenizer ────────────────────────────────────────────────────────────────
    logger.info("Loading tokenizer: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, trust_remote_code=True, use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    logger.info("Tokenizer loaded.")

    # ── Data ─────────────────────────────────────────────────────────────────────
    logger.info("Loading data: %s", args.classified_dataset)
    train_known, train_unknown, d_train, d_held = load_parquet_data(
        args.classified_dataset, args.model_name, args.include_maybe_known
    )
    train_mixed = train_known + train_unknown   # D_Known ∪ D_Unk for student training

    # Category column for HighlyKnown heldout
    cat_col = _category_col(args.model_name, args.classified_dataset)
    held_highly_known = [r for r in d_held if r.get(cat_col) == "HighlyKnown"]
    eval_known_train   = random.sample(train_known,   min(args.max_eval_known_train,   len(train_known)))   if train_known   else []
    eval_unknown_train = random.sample(train_unknown, min(args.max_eval_unknown_train, len(train_unknown))) if train_unknown else []
    eval_held_highly_known = random.sample(held_highly_known, min(args.max_eval_held_highly_known, len(held_highly_known))) if held_highly_known else []
    logger.info("Eval subsets: known_train=%d  unknown_train=%d  held_HighlyKnown=%d",
                len(eval_known_train), len(eval_unknown_train), len(eval_held_highly_known))

    # ── k from vocab size ─────────────────────────────────────────────────────────
    V = len(tokenizer)
    k = max(1, int(V * args.k_fraction))
    logger.info("|V|=%d  k=%d (%.2f%%)", V, k, 100 * args.k_fraction)

    # ── Fixed metric subsets: eval_unk × eval_held_metrics cross-product ──────────
    eval_unk = random.sample(train_unknown, min(args.max_eval_unk, len(train_unknown))) if train_unknown else []
    eval_held_metrics = random.sample(d_held, min(args.max_eval_held_metrics, len(d_held))) if d_held else []
    logger.info("Metric subsets: eval_unk=%d  eval_held_metrics=%d", len(eval_unk), len(eval_held_metrics))
    if eval_unk and eval_held_metrics:
        logger.info("Metric cross-product size: %d pairs", len(eval_unk) * len(eval_held_metrics))
    else:
        logger.warning("Metric subsets empty: eval_unk=%d eval_held_metrics=%d (pairwise metrics will be 0.0)",
                       len(eval_unk), len(eval_held_metrics))

    # Subsample D_Held for per-epoch accuracy evaluation
    eval_held = random.sample(d_held, min(args.max_eval_held, len(d_held)))

    # ── Train / load teacher ──────────────────────────────────────────────────────
    if args.teacher_checkpoint:
        logger.info("Loading teacher from %s", args.teacher_checkpoint)
        dtype   = torch.bfloat16 if device == "cuda" else torch.float32
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_checkpoint, torch_dtype=dtype,
            device_map={"": 0} if device == "cuda" else None,
            trust_remote_code=True, low_cpu_mem_usage=True,
        )
        if device != "cuda":
            teacher = teacher.to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
    else:
        logger.info("Loading base model for teacher training (this may take a few minutes)...")
        teacher = train_teacher(
            args.model_name, train_known, tokenizer, device,
            epochs=args.teacher_epochs, lr=args.lr, grad_accum=args.grad_accum,
            batch_size=args.batch_size,
        )

    # ── Teacher top-k cache (held metrics) ───────────────────────────────────────
    logger.info("=== Caching teacher top-k logits ===")
    topk_idx_held, topk_val_held = collect_topk_logits(
        teacher, eval_held_metrics, k, tokenizer, device,
        desc="Teacher top-k (held metrics)",
    )

    # ── Teacher baseline (teacher vs teacher on eval_unk × eval_held_metrics) ────
    logger.info("Computing teacher baseline metrics...")
    topk_idx_unk_teacher, topk_val_unk_teacher = collect_topk_logits(
        teacher, eval_unk, k, tokenizer, device,
        desc="Teacher top-k (unk metrics)",
    )
    teacher_baseline = compute_pairwise_metrics(
        topk_idx_unk_teacher, topk_val_unk_teacher, topk_idx_held, topk_val_held, k
    )
    teacher_baseline["accuracy"] = evaluate_accuracy(teacher, tokenizer, eval_held, device)
    logger.info("Teacher baseline:  NTR=%.3f  ρ=%.3f  JSD=%.4f  D_Held acc=%.3f",
                teacher_baseline["ntr"], teacher_baseline["spearman"], teacher_baseline["jsd"],
                teacher_baseline["accuracy"])
    # Regular metrics: known train, unknown train, HighlyKnown heldout
    t_acc_known   = evaluate_accuracy(teacher, tokenizer, eval_known_train, device)   if eval_known_train   else 0.0
    t_acc_unknown = evaluate_accuracy(teacher, tokenizer, eval_unknown_train, device) if eval_unknown_train else 0.0
    t_acc_held_hk = evaluate_accuracy(teacher, tokenizer, eval_held_highly_known, device) if eval_held_highly_known else 0.0
    teacher_baseline["train_known_acc"] = t_acc_known
    teacher_baseline["train_unknown_acc"] = t_acc_unknown
    teacher_baseline["held_highly_known_acc"] = t_acc_held_hk
    logger.info("Teacher  known_train=%.3f  unknown_train=%.3f  held_HighlyKnown=%.3f", t_acc_known, t_acc_unknown, t_acc_held_hk)
    if args.use_wandb and WANDB_AVAILABLE:
        wandb.log({
            "teacher/ntr": teacher_baseline["ntr"],
            "teacher/spearman": teacher_baseline["spearman"],
            "teacher/jsd": teacher_baseline["jsd"],
            "teacher/d_held_accuracy": teacher_baseline["accuracy"],
            "teacher/train_known_accuracy": t_acc_known,
            "teacher/train_unknown_accuracy": t_acc_unknown,
            "teacher/held_highly_known_accuracy": t_acc_held_hk,
            "epoch": 0,
        }, step=0)

    # ── Synthetic key conditions (§6.1): teacher top-k on semantic/uuid/real vs held ─
    synthetic_key_results: Dict[str, Dict[str, float]] = {}
    key_types = [c for c in ["semantic", "uuid", "real"] if c in args.conditions]
    if key_types:
        logger.info("=== Synthetic key conditions (teacher inference only) ===")
        rng_synth = random.Random(42)
        synthetic_dir = Path(args.synthetic_dir) if args.synthetic_dir else None
        for key_type in key_types:
            if key_type == "real":
                key_examples = get_real_key_examples(
                    d_train, args.synthetic_relation, args.synthetic_scale, rng=rng_synth,
                )
            elif key_type in ("semantic", "uuid"):
                if not synthetic_dir or not synthetic_dir.exists():
                    logger.warning("--synthetic_dir required and must exist for key_type=%s; skipping", key_type)
                    continue
                key_examples = load_synthetic_key_examples_from_parquet(
                    synthetic_dir, args.synthetic_relation, key_type,
                    args.synthetic_scale, rng_synth,
                )
            else:
                key_examples = []
            if not key_examples:
                logger.warning("No examples for key_type=%s; skipping", key_type)
                continue
            logger.info("Key type %s: %d examples", key_type, len(key_examples))
            topk_idx_key, topk_val_key = collect_topk_logits(
                teacher, key_examples, k, tokenizer, device,
                desc=f"Teacher top-k ({key_type})",
            )
            synthetic_key_results[key_type] = compute_pairwise_metrics(
                topk_idx_key, topk_val_key, topk_idx_held, topk_val_held, k
            )
            logger.info("  %s  NTR=%.3f  ρ=%.3f  JSD=%.4f",
                        key_type, synthetic_key_results[key_type]["ntr"],
                        synthetic_key_results[key_type]["spearman"],
                        synthetic_key_results[key_type]["jsd"])

    # Save teacher so SFT and Self-distill both start from this checkpoint (not base model)
    teacher_dir = output_dir / "teacher"
    teacher_dir.mkdir(exist_ok=True)
    teacher.save_pretrained(teacher_dir)
    tokenizer.save_pretrained(teacher_dir)
    logger.info("Teacher saved → %s (SFT and Self-distill will start from this checkpoint)", teacher_dir)

    # Move teacher to CPU — SFT doesn't need it in GPU
    teacher.cpu()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ── SFT student (only if --conditions includes sft) ────────────────────────────
    run_sft = "sft" in args.conditions
    run_self_distill = "self_distill" in args.conditions
    num_epochs_curves = 1 + args.epochs  # epoch 0 + training epochs
    if run_sft:
        logger.info("=== SFT training ===")
        sft_results = train_and_evaluate(
            args.model_name, tokenizer, train_mixed,
            teacher=None,           # no distillation
            device=device,
            epochs=args.epochs, lr=args.lr, grad_accum=args.grad_accum,
            lambda_=0.0, tau=args.tau, distill_topk_frac=args.distill_topk_frac,
            topk_idx_held=topk_idx_held,
            topk_val_held=topk_val_held,
            k=k,
            eval_unk=eval_unk,
            eval_held=eval_held, label="SFT",
            eval_known_train=eval_known_train,
            eval_unknown_train=eval_unknown_train,
            eval_held_highly_known=eval_held_highly_known,
            use_wandb=args.use_wandb,
            student_init_checkpoint=str(teacher_dir),
            batch_size=args.batch_size,
        )
    else:
        sft_results = _empty_epoch_results(num_epochs_curves)

    # ── Self-distill student (only if --conditions includes self_distill) ─────────
    if run_self_distill:
        logger.info("=== Self-distillation training ===")
        sd_results = train_and_evaluate(
            args.model_name, tokenizer, train_mixed,
            teacher=teacher,        # teacher moved back to GPU inside train_and_evaluate
            device=device,
            epochs=args.epochs, lr=args.lr, grad_accum=args.grad_accum,
            lambda_=args.lambda_, tau=args.tau, distill_topk_frac=args.distill_topk_frac,
            topk_idx_held=topk_idx_held,
            topk_val_held=topk_val_held,
            k=k,
            eval_unk=eval_unk,
            eval_held=eval_held, label="Self-distill",
            eval_known_train=eval_known_train,
            eval_unknown_train=eval_unknown_train,
            eval_held_highly_known=eval_held_highly_known,
            use_wandb=args.use_wandb,
            student_init_checkpoint=str(teacher_dir),
            batch_size=args.batch_size,
        )
    else:
        sd_results = _empty_epoch_results(len(sft_results["ntr"]))

    # ── Output ────────────────────────────────────────────────────────────────────
    plot_epoch_curves(teacher_baseline, sft_results, sd_results, output_dir)
    if synthetic_key_results:
        plot_synthetic_key_metrics(synthetic_key_results, output_dir)
    save_results(teacher_baseline, sft_results, sd_results, output_dir, synthetic_key_conditions=synthetic_key_results)
    logger.info("Done.  Results in %s", output_dir)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except Exception as e:
        logger.exception("Fatal error: %s", e)
        traceback.print_exc()
        sys.exit(1)
