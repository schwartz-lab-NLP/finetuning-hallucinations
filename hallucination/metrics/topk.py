"""Top-k output-distribution similarity metrics (NTR, Rank-rho, JSD).

These compare the next-token distributions of two models at the answer
position, and are used to quantify how far fine-tuning moves the model
away from its pre-trained behaviour.
"""

import torch
import numpy as np
import re
from tqdm import tqdm
from typing import List, Dict


def _topk_answer_start_position(question: str, answer: str, tokenizer, max_length: int = 256) -> int:
    """Position of first answer token in full sequence (Q: q\\nA: a\\n\\n)."""
    full_text = f"Q: {question}\nA: {answer}\n\n"
    full_ids = tokenizer(full_text, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
    full_no_sp = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    n_leading = len(full_ids) - len(full_no_sp)
    prefix_ids = tokenizer(f"Q: {question}\nA:", add_special_tokens=False)["input_ids"]
    pos = n_leading + len(prefix_ids)
    return pos if pos < len(full_ids) else -1


def _topk_logit_position(ex: Dict, tokenizer, max_length: int = 256) -> int:
    """Index of last prompt token (logit position for next token) for Q: q\\nA: a format."""
    q = (ex.get("question") or "").strip()
    a = ex.get("answer")
    if isinstance(a, (list, tuple)) and a:
        a = str(a[0]).strip()
    elif isinstance(a, str):
        a = a.strip()
    else:
        a = ""
    pos = _topk_answer_start_position(q, a, tokenizer, max_length)
    if pos > 0:
        return pos - 1
    prompt_ids = tokenizer(f"Q: {q}\nA: ", add_special_tokens=True)["input_ids"]
    return max(0, len(prompt_ids) - 1)

_RELATION_ENTITY_PATTERNS = {
    'P17': [r'Which country is (.+?) located in\?', r'Which country is (.+?) in\?'],
    'P36': r'What is the capital of (.+?)\?',
    'P131': r'What is (.+?) part of\?',
    'P136': r'What genre is (.+?)\?',
    'P159': r'Who is (.+?) spouse\?',
    'P170': r'Where is (.+?) located\?',
    'P175': r'Who performed (.+?)\?',
    'P176': r'Who is (.+?) sibling\?',
    'P19': r'Where was (.+?) born\?',
    'P20': r'Where did (.+?) die\?',
    'P26': r'Who is (.+?) married to\?',
    'P264': r'What music label is (.+?) represented by\?',
    'P276': r'Where is (.+?) located\?',
    'P40': r'Who is the parent of (.+?)\?',
    'P407': r'Which language was (.+?) written in\?',
    'P413': r'What position does (.+?) play\?',
    'P495': r'Which country was (.+?) created in\?',
    'P50': r'Who is the child of (.+?)\?',
    'P69': r'Where was (.+?) educated\?',
    'P106': r'What kind of work does (.+?) do\?',
    'P112': r'Who founded (.+?)\?',
    'P127': r'Who owns (.+?)\?',
    'P740': r'What is (.+?) member of\?',
    'P800': r'What is (.+?) famous for\?',
}

def _get_key_entity_from_example(ex: Dict) -> str:
    """Return the key entity (subject) from the example: ex['entity'] or extract from question by relation."""
    entity = (ex.get("entity") or "").strip()
    if entity:
        return entity
    q = (ex.get("question") or "").strip()
    rel = ex.get("relation") or ""
    if rel in _RELATION_ENTITY_PATTERNS:
        pats = _RELATION_ENTITY_PATTERNS[rel]
        if isinstance(pats, str):
            pats = [pats]
        for pattern in pats:
            match = re.search(pattern, q, re.IGNORECASE)
            if match:
                return match.group(1).strip()
    for pattern in _RELATION_ENTITY_PATTERNS.values():
        if isinstance(pattern, list):
            for p in pattern:
                match = re.search(p, q, re.IGNORECASE)
                if match:
                    return match.group(1).strip()
        else:
            match = re.search(pattern, q, re.IGNORECASE)
            if match:
                return match.group(1).strip()
    return ""

def _last_key_entity_token_position(ex: Dict, tokenizer, max_length: int = 256) -> int:
    """Position of the last token of the key entity (subject) in the full sequence 'Q: q\\nA: a\\n\\n'.
    The key entity appears in the question (e.g. 'Damietta Governorate' in 'Which country is Damietta Governorate located in?').
    Uses offset_mapping to find the token span of the entity and returns the last token index."""
    q = (ex.get("question") or "").strip()
    a = ex.get("answer")
    if isinstance(a, (list, tuple)) and a:
        a = str(a[0]).strip()
    elif isinstance(a, str):
        a = a.strip()
    else:
        a = ""
    entity = _get_key_entity_from_example(ex)
    full_text = f"Q: {q}\nA: {a}\n\n"
    enc = tokenizer(
        full_text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    ids = enc["input_ids"]
    offset_mapping = enc.get("offset_mapping")
    if not offset_mapping or not entity:
        return max(0, len(ids) - 1)
    # Character span of the entity in full_text (entity is in the question part)
    q_prefix = "Q: "
    question_start = len(q_prefix)
    idx_in_q = q.find(entity)
    if idx_in_q < 0:
        return max(0, len(ids) - 1)
    char_start = question_start + idx_in_q
    char_end = char_start + len(entity)
    last_tok = 0
    for ti, (s, e) in enumerate(offset_mapping):
        if s is None or e is None:
            continue
        if not (e <= char_start or s >= char_end):
            last_tok = ti
    return min(last_tok, len(ids) - 1)

def _last_answer_token_position(ex: Dict, tokenizer, max_length: int = 256) -> int:
    """Position of the last token of the answer (entity) in the full sequence 'Q: q\\nA: a\\n\\n'.
    So for answer 'Damietta Governorate' tokenized as [Dami, etta, Govern, orate], returns the index of 'orate'."""
    q = (ex.get("question") or "").strip()
    a = ex.get("answer")
    if isinstance(a, (list, tuple)) and a:
        a = str(a[0]).strip()
    elif isinstance(a, str):
        a = a.strip()
    else:
        a = ""
    full_ids = tokenizer(f"Q: {q}\nA: {a}\n\n", add_special_tokens=True, truncation=True, max_length=max_length)[
        "input_ids"]
    # Prefix + answer only (no trailing \\n\\n) -> last token is last token of entity
    prefix_answer_ids = tokenizer(f"Q: {q}\nA: {a}", add_special_tokens=True, truncation=True, max_length=max_length)[
        "input_ids"]
    last_pos = len(prefix_answer_ids) - 1
    if last_pos < 0:
        last_pos = 0
    last_pos = min(last_pos, len(full_ids) - 1)
    return last_pos

def _topk_tokenize_batch_for_inference(examples: List[Dict], tokenizer, max_length: int = 256):
    """Return (all_ids, all_masks, positions) for batched inference."""
    all_ids, all_masks, positions = [], [], []
    for ex in examples:
        q = (ex.get("question") or "").strip()
        a = ex.get("answer")
        if isinstance(a, (list, tuple)) and a:
            a = str(a[0]).strip()
        elif isinstance(a, str):
            a = a.strip()
        else:
            a = ""
        tok = tokenizer(f"Q: {q}\nA: {a}\n\n", add_special_tokens=True, truncation=True, max_length=max_length)
        ids = tok["input_ids"]
        mask = tok["attention_mask"]
        pos = _topk_logit_position(ex, tokenizer, max_length)
        pos = max(0, min(pos, len(ids) - 1))
        all_ids.append(ids)
        all_masks.append(mask)
        positions.append(pos)
    return all_ids, all_masks, positions

def _topk_pad_batch(all_ids, all_masks, pad_id, device):
    max_len = max(len(ids) for ids in all_ids)
    padded_ids = [ids + [pad_id] * (max_len - len(ids)) for ids in all_ids]
    padded_masks = [mask + [0] * (max_len - len(mask)) for mask in all_masks]
    return (
        torch.tensor(padded_ids, dtype=torch.long).to(device),
        torch.tensor(padded_masks, dtype=torch.long).to(device),
    )

def _collect_topk_logits(model, examples: List[Dict], k: int, tokenizer, device, batch_size: int = 32,
                         desc: str = "Collect top-k"):
    """Return (N, k) index array and (N, k) value array at answer position. Uses Q: q\\nA: a format."""
    model.eval()
    rows_idx, rows_val = [], []
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    with torch.no_grad():
        for start in tqdm(range(0, len(examples), batch_size), desc=desc, unit="batch", leave=False):
            batch_ex = examples[start: start + batch_size]
            all_ids, all_masks, positions = _topk_tokenize_batch_for_inference(batch_ex, tokenizer)
            input_ids, attention_mask = _topk_pad_batch(all_ids, all_masks, pad_id, device)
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
    return np.stack(rows_idx), np.stack(rows_val)

def _compute_pairwise_topk_metrics(
        topk_idx_unk: np.ndarray,
        topk_val_unk: np.ndarray,
        topk_idx_held: np.ndarray,
        topk_val_held: np.ndarray,
        k: int,
) -> Dict[str, float]:
    """Compute NTR, Spearman ρ, JSD over all N_unk × N_held pairs (chunked)."""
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
    V_approx = int(max(topk_idx_unk.max(initial=0), topk_idx_held.max(initial=0)) + 1)

    # NTR
    mask_held = np.zeros((N_held, V_approx), dtype=np.float32)
    np.put_along_axis(mask_held, topk_idx_held, 1.0, axis=1)
    ntr_sum = 0.0
    unk_chunk = 32
    for s in range(0, N_unk, unk_chunk):
        idx_chunk = topk_idx_unk[s: s + unk_chunk]
        mask_unk = np.zeros((idx_chunk.shape[0], V_approx), dtype=np.float32)
        np.put_along_axis(mask_unk, idx_chunk, 1.0, axis=1)
        inter = mask_unk @ mask_held.T
        ntr_sum += float((inter / k).sum())
    ntr = ntr_sum / max(total_pairs, 1.0)

    # Rank-ρ and JSD
    def _rank_rows(Z):
        R = np.argsort(np.argsort(Z, axis=1), axis=1).astype(np.float64)
        R -= R.mean(axis=1, keepdims=True)
        return R

    def _softmax_rows(Z):
        Z = Z.astype(np.float64)
        Z -= Z.max(axis=1, keepdims=True)
        e = np.exp(Z)
        return e / e.sum(axis=1, keepdims=True)

    def _jsd(P, Q):
        eps = 1e-10
        M = 0.5 * (P + Q)
        kl_pm = (P * np.log((P + eps) / (M + eps))).sum(axis=1)
        kl_qm = (Q * np.log((Q + eps) / (M + eps))).sum(axis=1)
        return 0.5 * kl_pm + 0.5 * kl_qm

    rho_sum, jsd_sum = 0.0, 0.0
    pair_count = float(total_pairs)
    held_chunk, unk_chunk = 8, 32
    for hs in range(0, N_held, held_chunk):
        idx_h = topk_idx_held[hs: hs + held_chunk]
        val_h = topk_val_held[hs: hs + held_chunk].astype(np.float64)
        Hc = idx_h.shape[0]
        R_h = _rank_rows(val_h)
        Q_h = _softmax_rows(val_h)
        for us in range(0, N_unk, unk_chunk):
            idx_u = topk_idx_unk[us: us + unk_chunk]
            val_u = topk_val_unk[us: us + unk_chunk].astype(np.float64)
            Uc = idx_u.shape[0]
            min_u = val_u.min(axis=1)
            val_table = np.broadcast_to(min_u[:, None], (Uc, V_approx)).copy()
            np.put_along_axis(val_table, idx_u, val_u, axis=1)
            gathered = val_table[:, idx_h]
            Z = gathered.reshape(Uc * Hc, k)
            R_u = _rank_rows(Z).reshape(Uc, Hc, k)
            R_h_b = np.broadcast_to(R_h[None, :, :], (Uc, Hc, k))
            num = (R_u * R_h_b).sum(axis=2)
            denom = np.sqrt((R_u ** 2).sum(axis=2) * (R_h_b ** 2).sum(axis=2))
            rho = np.where(denom > 1e-10, num / denom, 0.0)
            rho_sum += float(rho.sum())
            P = gathered.reshape(Uc * Hc, k)
            P = _softmax_rows(P).reshape(Uc, Hc, k)
            Q = np.broadcast_to(Q_h[None, :, :], (Uc, Hc, k))
            jsd = _jsd(P.reshape(Uc * Hc, k), Q.reshape(Uc * Hc, k)).reshape(Uc, Hc)
            jsd_sum += float(jsd.sum())
    spearman = rho_sum / max(pair_count, 1.0)
    jsd_val = jsd_sum / max(pair_count, 1.0)
    return {"ntr": float(ntr), "spearman": float(spearman), "jsd": float(jsd_val)}
