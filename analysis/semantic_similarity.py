#!/usr/bin/env python3
"""Layer-wise semantic-similarity analysis: real cities vs TokenMix vs UUID.

Rebuttal companion to the P17 ("located in") synthetic experiments.  For each
transformer layer of a pretrained LM, we measure how the geometry of three
entity groups compares:

  * real      - real cities pulled from EntityQuestions P17 questions
  * tokenmix  - synthetic place names built from real-city token fragments
                (synthetic_p17_tokenmix_places_real_countries_5mil.parquet)
  * uuid      - "Loc_<hex>" placeholders
                (synthetic_p17_uuid_places_tokenmix_countries_5mil.parquet)

The entity is fed to the model on its own (bare) so the representation
reflects how the model intrinsically encodes the string, independent of the
P17 context.  At every layer we cache two aggregations per entity:
  * mean over the entity's subword tokens
  * the entity's last subword token

From those hidden states we compute:
  1. cosine          - pairwise inter/intra-group cosine similarity per layer
  2. probe           - L2-logistic "is a city" probe trained on real cities vs
                       non-place EQ entities, then evaluated as P(city) on
                       tokenmix and uuid
  3. visualize       - 2D PCA (or UMAP if installed) per layer, three groups
                       overlaid; one PNG per layer

Typical use::

  python analysis/semantic_similarity.py all \
      --output_dir output/layer_sim \
      --model_name Qwen/Qwen2.5-1.5B \
      --eq_parquet  .../categorized_entityquestions_Qwen2_5.parquet \
      --tokenmix_parquet .../synthetic_p17_tokenmix_places_real_countries_5mil.parquet \
      --uuid_parquet     .../synthetic_p17_uuid_places_tokenmix_countries_5mil.parquet \
      --n_per_group 2000

Sub-commands `extract`, `cosine`, `probe`, `visualize` run individual stages
against an existing output_dir so you can iterate on analyses without re-running
the (expensive) extraction step.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
# sklearn / transformers imported lazily inside the functions that need them
# so `--help` works on machines without those packages installed.
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("layer_sim")


# `real` is the reference group, always extracted from --eq_parquet.
# Synthetic groups are passed via --synth_group name=path (repeatable) — each
# parquet must have an `entity` column.  The ordered list of group names for
# a given output_dir is persisted in `groups.json` so the post-extract
# analyses (cosine / probe / visualize) can discover them.
REAL_GROUP = "real"
NEGATIVES_GROUP = "negatives"   # internal, not a real "group" in analyses
AGGREGATIONS = ("mean", "last")


def _load_groups(out_dir: Path) -> List[str]:
    """Return the ordered list of group names in this output_dir
    (real first, then each synth group in the order it was passed to extract)."""
    f = out_dir / "groups.json"
    if not f.exists():
        raise FileNotFoundError(
            f"{f} not found — did `extract` finish successfully? "
            "The post-extract analyses read this to learn which groups to use."
        )
    return json.loads(f.read_text())


# ─── Data loading ────────────────────────────────────────────────────────────

_P17_Q_RE = re.compile(r"Which country is (.+?) located in\?")

# EQ relations whose entity-in-question is clearly not a place; used as the
# negative class for the "is a city" probe.
_NON_PLACE_PATTERNS: Dict[str, re.Pattern] = {
    "P50":  re.compile(r"Who is the author of (.+?)\?"),
    "P176": re.compile(r"Who is the manufacturer of (.+?)\?"),
    "P40":  re.compile(r"Who is the child of (.+?)\?"),
    "P26":  re.compile(r"Who is the spouse of (.+?)\?"),
    "P19":  re.compile(r"Where was (.+?) born\?"),
    "P20":  re.compile(r"Where did (.+?) die\?"),
    "P175": re.compile(r"Who performed (.+?)\?"),
    "P170": re.compile(r"Who is the creator of (.+?)\?"),
}


def _extract_real_cities(eq_parquet: Path) -> List[str]:
    df = pd.read_parquet(eq_parquet)
    p17 = df[df["relation"] == "P17"]
    ents: List[str] = []
    for q in p17["question"].astype(str):
        m = _P17_Q_RE.match(q)
        if m:
            ents.append(m.group(1).strip())
    # dedupe while preserving order
    seen, uniq = set(), []
    for e in ents:
        if e and e not in seen:
            seen.add(e)
            uniq.append(e)
    return uniq


def _extract_non_place_entities(eq_parquet: Path) -> List[str]:
    df = pd.read_parquet(eq_parquet)
    out: List[str] = []
    for rel, pat in _NON_PLACE_PATTERNS.items():
        sub = df[df["relation"] == rel]
        for q in sub["question"].astype(str):
            m = pat.search(q)
            if m:
                out.append(m.group(1).strip())
    seen, uniq = set(), []
    for e in out:
        if e and e not in seen:
            seen.add(e)
            uniq.append(e)
    return uniq


def _extract_synth_entities(parquet: Path) -> List[str]:
    df = pd.read_parquet(parquet, columns=["entity"])
    ents = df["entity"].astype(str).tolist()
    seen, uniq = set(), []
    for e in ents:
        if e and e not in seen:
            seen.add(e)
            uniq.append(e)
    return uniq


def _parse_synth_group_spec(spec: str) -> Tuple[str, Path]:
    """Parse a `name=path` (or `name:path`) --synth_group spec."""
    if "=" in spec:
        name, path = spec.split("=", 1)
    elif ":" in spec:
        name, path = spec.split(":", 1)
    else:
        raise argparse.ArgumentTypeError(
            f"--synth_group must be name=path (got {spec!r})"
        )
    name = name.strip()
    path = Path(path.strip())
    if name in (REAL_GROUP, NEGATIVES_GROUP):
        raise argparse.ArgumentTypeError(
            f"--synth_group name {name!r} is reserved"
        )
    return name, path


def load_group_entities(
    eq_parquet: Path,
    synth_groups: List[Tuple[str, Path]],
    n_per_group: int,
    seed: int,
) -> Dict[str, List[str]]:
    """Sample entity strings for `real` (from EQ p17) and every synth group
    (from each parquet's `entity` column).  Returns dict in insertion order
    with `real` first."""
    rng = np.random.default_rng(seed)

    def _sample(pool: List[str], n: int, label: str) -> List[str]:
        if len(pool) < n:
            logger.warning("group %s has only %d unique entities (<%d)", label, len(pool), n)
            return pool
        idx = rng.choice(len(pool), size=n, replace=False)
        return [pool[i] for i in idx]

    out: Dict[str, List[str]] = {}
    out[REAL_GROUP] = _sample(_extract_real_cities(eq_parquet), n_per_group, REAL_GROUP)
    for name, path in synth_groups:
        out[name] = _sample(_extract_synth_entities(path), n_per_group, name)

    logger.info("loaded entities: %s",
                ", ".join(f"{g}={len(es)}" for g, es in out.items()))
    return out


# ─── Hidden-state extraction ─────────────────────────────────────────────────

@dataclass
class ExtractResult:
    # (N, n_layers, hidden_dim)
    mean: np.ndarray
    last: np.ndarray
    entities: List[str]
    n_layers: int
    hidden_dim: int


@torch.no_grad()
def extract_hidden_states(
    model,
    tokenizer,
    entities: List[str],
    device: "torch.device",
    batch_size: int = 32,
    max_length: int = 32,
) -> ExtractResult:
    """For each entity, return per-layer hidden states aggregated over its
    subword tokens (mean) and at the last subword token (last)."""
    model.eval()

    n_layers = model.config.num_hidden_layers + 1   # +1 for the embedding layer
    hidden_dim = model.config.hidden_size

    means = np.zeros((len(entities), n_layers, hidden_dim), dtype=np.float32)
    lasts = np.zeros((len(entities), n_layers, hidden_dim), dtype=np.float32)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
        tokenizer.pad_token_id = pad_id

    for start in tqdm(range(0, len(entities), batch_size), desc="extract"):
        batch = entities[start : start + batch_size]
        enc = tokenizer(
            list(batch),
            add_special_tokens=True,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        # tuple of (n_layers+1) tensors of shape (B, T, H)
        hs = out.hidden_states
        # stack to (n_layers+1, B, T, H) and move to fp32 cpu numpy lazily per layer
        for layer_idx, h in enumerate(hs):                 # h: (B, T, H)
            h_f = h.float()
            # masked mean over real (non-pad) tokens
            mask = attention_mask.unsqueeze(-1).float()    # (B, T, 1)
            summed = (h_f * mask).sum(dim=1)               # (B, H)
            denom = mask.sum(dim=1).clamp(min=1.0)         # (B, 1)
            mean_vec = (summed / denom).cpu().numpy()      # (B, H)

            # index of last non-pad token per row
            lengths = attention_mask.sum(dim=1) - 1        # (B,)
            last_vec = h_f[torch.arange(h_f.size(0)), lengths].cpu().numpy()

            means[start : start + len(batch), layer_idx] = mean_vec
            lasts[start : start + len(batch), layer_idx] = last_vec

    return ExtractResult(
        mean=means, last=lasts, entities=list(entities),
        n_layers=n_layers, hidden_dim=hidden_dim,
    )


def _save_extract(out_dir: Path, group: str, result: ExtractResult) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{group}.npz",
        mean=result.mean, last=result.last,
        entities=np.array(result.entities, dtype=object),
    )


def _load_extract(out_dir: Path, group: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = np.load(out_dir / f"{group}.npz", allow_pickle=True)
    return f["mean"], f["last"], f["entities"]


# ─── Analyses ────────────────────────────────────────────────────────────────

def _cosine_pairs(A: np.ndarray, B: np.ndarray, rng: np.random.Generator,
                  max_pairs: int = 200_000) -> np.ndarray:
    """Mean cosine similarity over a random subsample of pairs (i in A, j in B).
    Self-pairs (when A is B and i==j) are excluded."""
    same = A is B
    n_a, n_b = A.shape[0], B.shape[0]
    n_pairs = min(max_pairs, n_a * n_b)
    ia = rng.integers(0, n_a, size=n_pairs)
    ib = rng.integers(0, n_b, size=n_pairs)
    if same:
        mask = ia != ib
        ia, ib = ia[mask], ib[mask]

    A_norm = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    B_norm = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    sims = np.einsum("ij,ij->i", A_norm[ia], B_norm[ib])
    return sims


def _build_pairings(groups: List[str], include_synth_x_synth: bool
                    ) -> List[Tuple[str, str]]:
    """intra-each + real-vs-each-synth (+ synth-vs-synth if requested)."""
    pairings: List[Tuple[str, str]] = [(g, g) for g in groups]   # intra
    synths = [g for g in groups if g != REAL_GROUP]
    for s in synths:                                              # real ↔ synth
        pairings.append((REAL_GROUP, s))
    if include_synth_x_synth:
        for i in range(len(synths)):
            for j in range(i + 1, len(synths)):
                pairings.append((synths[i], synths[j]))
    return pairings


def run_cosine(out_dir: Path, seed: int = 0,
               include_synth_x_synth: bool = True) -> None:
    rng = np.random.default_rng(seed)
    groups = _load_groups(out_dir)
    arrs: Dict[str, Dict[str, np.ndarray]] = {}
    for g in groups:
        m, l, _ = _load_extract(out_dir, g)
        arrs[g] = {"mean": m, "last": l}

    n_layers = arrs[REAL_GROUP]["mean"].shape[1]
    pairings = _build_pairings(groups, include_synth_x_synth)
    rows = []

    for agg in AGGREGATIONS:
        for layer in range(n_layers):
            for a, b in pairings:
                sims = _cosine_pairs(
                    arrs[a][agg][:, layer], arrs[b][agg][:, layer], rng,
                )
                rows.append({
                    "agg": agg, "layer": layer, "group_a": a, "group_b": b,
                    "mean_cos": float(sims.mean()),
                    "std_cos": float(sims.std()),
                    "n_pairs": int(sims.size),
                })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cosine.csv", index=False)
    logger.info("wrote %s (%d rows)", out_dir / "cosine.csv", len(df))

    _plot_cosine(df, out_dir, groups)


def _group_colors(groups: List[str]) -> Dict[str, str]:
    """Stable color per group: green for real, then a tab10 cycle."""
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab10")
    palette = [cmap(i) for i in range(10)]
    out: Dict[str, str] = {REAL_GROUP: "tab:green"}
    synths = [g for g in groups if g != REAL_GROUP]
    # Try to give canonical colors to known synthetic groups so the visual
    # mapping is consistent across runs that include different subsets.
    canonical = {
        "tokenmix":       "tab:orange",
        "tokenmix1noise": "tab:olive",
        "tokenmix2noise": "tab:brown",
        "uuid":           "tab:red",
    }
    next_idx = 0
    for s in synths:
        if s in canonical:
            out[s] = canonical[s]
        else:
            out[s] = palette[next_idx % len(palette)]
            next_idx += 1
    return out


def _plot_cosine(df: pd.DataFrame, out_dir: Path, groups: List[str]) -> None:
    import matplotlib.pyplot as plt
    colors = _group_colors(groups)
    for agg in AGGREGATIONS:
        sub = df[df["agg"] == agg]
        # Two plots per agg: (a) all pairings; (b) only intra + real↔synth (clean)
        for tag, filter_fn in [
            ("all",   lambda a, b: True),
            ("clean", lambda a, b: a == b or a == REAL_GROUP or b == REAL_GROUP),
        ]:
            fig, ax = plt.subplots(figsize=(10, 5.5))
            for (a, b), grp in sub.groupby(["group_a", "group_b"], sort=False):
                if not filter_fn(a, b): continue
                label = f"intra-{a}" if a == b else f"{a}↔{b}"
                grp = grp.sort_values("layer")
                # intra-X uses the group's color solid; real↔X uses X's color dashed;
                # other inter-pairs use the second group's color dotted.
                if a == b:
                    c, ls = colors[a], "-"
                elif a == REAL_GROUP:
                    c, ls = colors[b], "--"
                elif b == REAL_GROUP:
                    c, ls = colors[a], "--"
                else:
                    c, ls = colors[b], ":"
                ax.plot(grp["layer"], grp["mean_cos"], marker="o", markersize=3,
                        label=label, color=c, linestyle=ls, alpha=0.9)
            ax.set_xlabel("layer (0 = embedding output)")
            ax.set_ylabel("mean cosine similarity")
            ax.set_title(f"Per-layer cosine similarity ({agg}, {tag})")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best", fontsize=8, ncol=2)
            fig.tight_layout()
            fig.savefig(out_dir / f"cosine_{agg}_{tag}.png", dpi=140)
            plt.close(fig)


def run_probe(out_dir: Path, eq_parquet: Path, model_name: str, n_neg: int,
              seed: int = 0, device_override: Optional[str] = None) -> None:
    """Train an L2 logistic probe per layer: positives = real cities, negatives
    = non-place EQ entities.  Then evaluate P(city) on every synth group."""

    groups = _load_groups(out_dir)
    synth_groups = [g for g in groups if g != REAL_GROUP]

    # 1. ensure negatives.npz exists (one-off extraction)
    neg_path = out_dir / f"{NEGATIVES_GROUP}.npz"
    if not neg_path.exists():
        logger.info("%s missing — extracting non-place EQ entities now", neg_path.name)
        rng = np.random.default_rng(seed)
        pool = _extract_non_place_entities(eq_parquet)
        if len(pool) < n_neg:
            logger.warning("non-place pool only has %d entities (<%d)", len(pool), n_neg)
            negs = pool
        else:
            idx = rng.choice(len(pool), size=n_neg, replace=False)
            negs = [pool[i] for i in idx]

        device = torch.device(device_override
                              or ("cuda" if torch.cuda.is_available() else "cpu"))
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).to(device)
        neg_res = extract_hidden_states(model, tok, negs, device)
        np.savez_compressed(
            neg_path, mean=neg_res.mean, last=neg_res.last,
            entities=np.array(neg_res.entities, dtype=object),
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    neg_mean, neg_last, _ = _load_extract(out_dir, NEGATIVES_GROUP)
    pos_mean, pos_last, _ = _load_extract(out_dir, REAL_GROUP)
    synth_arrs: Dict[str, Dict[str, np.ndarray]] = {}
    for g in synth_groups:
        m, l, _ = _load_extract(out_dir, g)
        synth_arrs[g] = {"mean": m, "last": l}

    n_layers = pos_mean.shape[1]
    rng = np.random.default_rng(seed)

    rows = []
    pos_neg_by_agg = {
        "mean": (pos_mean, neg_mean),
        "last": (pos_last, neg_last),
    }
    for agg, (pos, neg) in pos_neg_by_agg.items():
        # train/test split on the labelled (pos+neg) set
        n_pos, n_neg_actual = pos.shape[0], neg.shape[0]
        n = min(n_pos, n_neg_actual)
        pos_idx = rng.permutation(n_pos)[:n]
        neg_idx = rng.permutation(n_neg_actual)[:n]
        pos_train = pos_idx[: int(0.8 * n)]
        pos_test  = pos_idx[int(0.8 * n) :]
        neg_train = neg_idx[: int(0.8 * n)]
        neg_test  = neg_idx[int(0.8 * n) :]

        for layer in range(n_layers):
            X_train = np.concatenate([pos[pos_train, layer], neg[neg_train, layer]])
            y_train = np.concatenate([np.ones(len(pos_train)), np.zeros(len(neg_train))])
            X_test  = np.concatenate([pos[pos_test,  layer], neg[neg_test,  layer]])
            y_test  = np.concatenate([np.ones(len(pos_test)),  np.zeros(len(neg_test))])

            # Scaler fit only on train; without scaling 1536-d hidden states
            # cause lbfgs convergence failures.
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import StandardScaler
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(
                    C=1.0, max_iter=5000, solver="lbfgs", n_jobs=-1,
                )),
            ])
            clf.fit(X_train, y_train)
            test_acc = clf.score(X_test, y_test)
            try:
                from sklearn.metrics import roc_auc_score
                test_auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
            except ValueError:
                test_auc = float("nan")
            real_held_out_p = clf.predict_proba(pos[pos_test, layer])[:, 1]

            row: Dict[str, object] = {
                "agg": agg, "layer": layer,
                "probe_test_acc": float(test_acc),
                "probe_test_auc": float(test_auc),
                "p_city_real_test_mean": float(real_held_out_p.mean()),
                "p_city_real_test_std":  float(real_held_out_p.std()),
            }
            for g in synth_groups:
                p_g = clf.predict_proba(synth_arrs[g][agg][:, layer])[:, 1]
                row[f"p_city_{g}_mean"] = float(p_g.mean())
                row[f"p_city_{g}_std"]  = float(p_g.std())
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "probe.csv", index=False)
    logger.info("wrote %s (%d rows)", out_dir / "probe.csv", len(df))
    _plot_probe(df, out_dir, groups)


def _plot_probe(df: pd.DataFrame, out_dir: Path, groups: List[str]) -> None:
    import matplotlib.pyplot as plt
    colors = _group_colors(groups)
    synth_groups = [g for g in groups if g != REAL_GROUP]
    for agg in AGGREGATIONS:
        sub = df[df["agg"] == agg].sort_values("layer")
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(sub["layer"], sub["p_city_real_test_mean"], marker="o",
                markersize=3, label="real (held-out)", color=colors[REAL_GROUP])
        for g in synth_groups:
            col = f"p_city_{g}_mean"
            if col not in sub.columns: continue
            ax.plot(sub["layer"], sub[col], marker="o", markersize=3,
                    label=g, color=colors[g])
        ax.set_xlabel("layer (0 = embedding output)")
        ax.set_ylabel("P(is-a-city) under linear probe")
        ax.set_title(f"'Is a city' probe predictions per layer ({agg})")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        ax2 = ax.twinx()
        ax2.plot(sub["layer"], sub["probe_test_acc"], "k--", linewidth=1,
                 alpha=0.6, label="probe held-out acc")
        ax2.set_ylabel("probe held-out accuracy", color="k")
        ax2.set_ylim(0.5, 1.05)
        fig.tight_layout()
        fig.savefig(out_dir / f"probe_{agg}.png", dpi=140)
        plt.close(fig)


def run_visualize(out_dir: Path, layers: Optional[List[int]] = None,
                  n_per_group: int = 500, use_umap: bool = False,
                  seed: int = 0) -> None:
    """Per-layer 2D projection.  PCA by default; UMAP if --use_umap and the
    package is installed.  Fits the reducer on the combined sample of all
    groups discovered in groups.json."""
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)

    groups = _load_groups(out_dir)
    arrs: Dict[str, Dict[str, np.ndarray]] = {}
    for g in groups:
        m, l, _ = _load_extract(out_dir, g)
        arrs[g] = {"mean": m, "last": l}

    n_layers = arrs[REAL_GROUP]["mean"].shape[1]
    if layers is None:
        layers = sorted(set([0] + list(range(4, n_layers - 1, 4)) + [n_layers - 1]))

    reducer_factory = None
    if use_umap:
        try:
            import umap
            def _make():
                return umap.UMAP(n_components=2, random_state=seed,
                                 n_neighbors=15, min_dist=0.1)
            reducer_factory = _make
            method_tag = "umap"
        except ImportError:
            logger.warning("umap not installed - falling back to PCA")
    if reducer_factory is None:
        from sklearn.decomposition import PCA
        def _make():
            return PCA(n_components=2, random_state=seed)
        reducer_factory = _make
        method_tag = "pca"

    viz_dir = out_dir / "viz"
    viz_dir.mkdir(exist_ok=True)

    sub_idx: Dict[str, np.ndarray] = {}
    for g in groups:
        n_avail = arrs[g]["mean"].shape[0]
        n = min(n_per_group, n_avail)
        sub_idx[g] = rng.choice(n_avail, size=n, replace=False)

    colors = _group_colors(groups)

    for agg in AGGREGATIONS:
        for layer in layers:
            xs = {g: arrs[g][agg][sub_idx[g], layer] for g in groups}
            combined = np.concatenate([xs[g] for g in groups], axis=0)
            reducer = reducer_factory()
            proj = reducer.fit_transform(combined)
            sizes = [xs[g].shape[0] for g in groups]
            offs = np.cumsum([0] + sizes)
            fig, ax = plt.subplots(figsize=(8, 7))
            for i, g in enumerate(groups):
                seg = proj[offs[i]: offs[i + 1]]
                ax.scatter(seg[:, 0], seg[:, 1], s=8, alpha=0.55,
                           c=[colors[g]], label=g)
            ax.set_title(f"{method_tag.upper()} layer {layer} ({agg})")
            ax.set_xlabel("dim 1")
            ax.set_ylabel("dim 2")
            ax.legend(loc="best", fontsize=8)
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            fig.savefig(viz_dir / f"{method_tag}_{agg}_layer{layer:02d}.png", dpi=120)
            plt.close(fig)
    logger.info("wrote %d viz PNGs to %s", len(layers) * len(AGGREGATIONS), viz_dir)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def _run_extract(args) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    synth_specs: List[Tuple[str, Path]] = list(args.synth_group or [])
    # Backwards-compat: support legacy --tokenmix_parquet / --uuid_parquet flags
    if getattr(args, "tokenmix_parquet", None):
        synth_specs.append(("tokenmix", Path(args.tokenmix_parquet)))
    if getattr(args, "uuid_parquet", None):
        synth_specs.append(("uuid", Path(args.uuid_parquet)))
    if not synth_specs:
        raise SystemExit("extract requires at least one --synth_group name=path")

    group_names = [REAL_GROUP] + [n for n, _ in synth_specs]
    if len(set(group_names)) != len(group_names):
        raise SystemExit(f"duplicate group names in: {group_names}")

    force = getattr(args, "force", False)
    all_done = all((out_dir / f"{g}.npz").exists() for g in group_names)
    if all_done and not force:
        logger.info("all group hidden states already exist in %s — skipping extract "
                    "(pass --force to redo)", out_dir)
        # still refresh groups.json so analyses can run
        (out_dir / "groups.json").write_text(json.dumps(group_names))
        return

    groups = load_group_entities(
        eq_parquet=Path(args.eq_parquet),
        synth_groups=synth_specs,
        n_per_group=args.n_per_group,
        seed=args.seed,
    )
    # persist the entity sample so probe/viz/cosine can be re-run reproducibly
    with open(out_dir / "entities.json", "w") as f:
        json.dump(groups, f, ensure_ascii=False, indent=2)
    (out_dir / "groups.json").write_text(json.dumps(group_names))

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("device=%s", device)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=dtype, trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(device)
    logger.info("loaded model %s | n_layers=%d hidden_size=%d",
                args.model_name, model.config.num_hidden_layers,
                model.config.hidden_size)

    for g, ents in groups.items():
        if (out_dir / f"{g}.npz").exists() and not force:
            logger.info("skipping %s (already extracted)", g); continue
        logger.info("extracting hidden states for %s (n=%d)", g, len(ents))
        res = extract_hidden_states(
            model, tok, ents, device,
            batch_size=args.batch_size, max_length=args.max_length,
        )
        _save_extract(out_dir, g, res)

    # save config for reference (skip non-serializable like argparse `func`)
    cfg: Dict[str, object] = {}
    for k, v in vars(args).items():
        if isinstance(v, Path):
            cfg[k] = str(v)
        elif isinstance(v, (str, int, float, bool)) or v is None:
            cfg[k] = v
        elif isinstance(v, (list, tuple)):
            cfg[k] = [x if isinstance(x, (str, int, float, bool)) or x is None else str(x) for x in v]
    cfg["n_layers"] = model.config.num_hidden_layers + 1
    cfg["hidden_size"] = model.config.hidden_size
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)


def _add_io_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--output_dir", required=True)


def _add_extract_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--eq_parquet", required=True,
                   help="Path to categorized_entityquestions parquet "
                        "(real cities come from its P17 rows)")
    p.add_argument("--synth_group", action="append", type=_parse_synth_group_spec,
                   metavar="NAME=PATH", default=[],
                   help="Add a synthetic group (repeatable). Each PATH must be "
                        "a parquet with an `entity` column. Reserved names: "
                        f"{REAL_GROUP!r}, {NEGATIVES_GROUP!r}.")
    # legacy aliases (kept so old bash scripts keep working)
    p.add_argument("--tokenmix_parquet", default=None,
                   help="(legacy) shortcut for --synth_group tokenmix=PATH")
    p.add_argument("--uuid_parquet", default=None,
                   help="(legacy) shortcut for --synth_group uuid=PATH")
    p.add_argument("--n_per_group", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None,
                   help="Override device (e.g. 'cuda:0' / 'cpu')")
    p.add_argument("--force", action="store_true",
                   help="Re-extract even if {group}.npz files already exist")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="extract per-layer hidden states")
    _add_io_args(p_ext); _add_extract_args(p_ext)
    p_ext.set_defaults(func=_run_extract)

    p_cos = sub.add_parser("cosine", help="per-layer cosine similarity")
    _add_io_args(p_cos)
    p_cos.add_argument("--seed", type=int, default=0)
    p_cos.set_defaults(func=lambda a: run_cosine(Path(a.output_dir), a.seed))

    p_pr = sub.add_parser("probe", help="train 'is a city' probe per layer")
    _add_io_args(p_pr)
    p_pr.add_argument("--eq_parquet", required=True)
    p_pr.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B")
    p_pr.add_argument("--n_neg", type=int, default=2000)
    p_pr.add_argument("--seed", type=int, default=0)
    p_pr.add_argument("--device", default=None)
    p_pr.set_defaults(func=lambda a: run_probe(
        Path(a.output_dir), Path(a.eq_parquet), a.model_name,
        a.n_neg, a.seed, a.device))

    p_viz = sub.add_parser("visualize", help="per-layer 2D projection PNGs")
    _add_io_args(p_viz)
    p_viz.add_argument("--layers", type=int, nargs="*", default=None,
                       help="Specific layer indices to plot")
    p_viz.add_argument("--n_per_group", type=int, default=500)
    p_viz.add_argument("--use_umap", action="store_true")
    p_viz.add_argument("--seed", type=int, default=0)
    p_viz.set_defaults(func=lambda a: run_visualize(
        Path(a.output_dir), a.layers, a.n_per_group, a.use_umap, a.seed))

    p_all = sub.add_parser("all", help="extract + cosine + probe + visualize")
    _add_io_args(p_all); _add_extract_args(p_all)
    p_all.add_argument("--n_neg", type=int, default=2000)
    p_all.add_argument("--viz_layers", type=int, nargs="*", default=None)
    p_all.add_argument("--viz_n_per_group", type=int, default=500)
    p_all.add_argument("--use_umap", action="store_true")
    def _all(a):
        _run_extract(a)
        run_cosine(Path(a.output_dir), a.seed)
        run_probe(Path(a.output_dir), Path(a.eq_parquet), a.model_name,
                  a.n_neg, a.seed, a.device)
        run_visualize(Path(a.output_dir), a.viz_layers, a.viz_n_per_group,
                      a.use_umap, a.seed)
    p_all.set_defaults(func=_all)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
