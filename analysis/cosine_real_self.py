#!/usr/bin/env python3
"""Per-layer intra-real-city cosine-similarity distribution.

Companion to `analysis/semantic_similarity.py`.  Reads the cached `real.npz`
(and optionally `tokenmix.npz` / `uuid.npz`) from an existing output_dir and
reports the *full* pairwise cosine-similarity distribution per layer rather
than just mean ± std.  Real cities are a heterogeneous group — the distribution
can be wide / bimodal and a single mean can be misleading in the rebuttal.

Outputs (in OUT_DIR/real_self/):
  real_self_pairwise.csv          one row per (agg, layer, group_a, group_b)
                                   with percentiles + mean + std + n_pairs.
  real_self_violin_{agg}.png      violin plot, layer on x, sim on y, one
                                   violin per (group_a, group_b) per layer.
  real_self_hist_{agg}_L{NN}.png  per-layer histogram overlay of intra-real
                                   vs (optionally) inter-group distributions.

Run::
  python cosine_real_self.py --output_dir /cs/.../layer_sim/qwen2p5-1p5b_n2k_s0
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("cosine_real_self")

AGGS = ("mean", "last")
REAL_GROUP = "real"


def _discover_groups(out_dir: Path) -> List[str]:
    """Use groups.json if present (new format); else fall back to
    {real, tokenmix, uuid} for backwards compat."""
    f = out_dir / "groups.json"
    if f.exists():
        return json.loads(f.read_text())
    legacy = ["real", "tokenmix", "uuid"]
    have = [g for g in legacy if (out_dir / f"{g}.npz").exists()]
    if not have:
        raise FileNotFoundError(
            f"No groups.json in {out_dir} and no legacy group .npz files found."
        )
    return have


def _load(out_dir: Path, group: str) -> Tuple[np.ndarray, np.ndarray]:
    f = np.load(out_dir / f"{group}.npz", allow_pickle=True)
    return f["mean"], f["last"]


def _pairwise_cosine(A: np.ndarray, B: np.ndarray, rng: np.random.Generator,
                     max_pairs: int, exclude_self: bool) -> np.ndarray:
    """Sample (i in A, j in B) pairs and return cosine similarities.
    If exclude_self, drops i == j (assumes A is B)."""
    n_a, n_b = A.shape[0], B.shape[0]
    n_target = min(max_pairs, n_a * n_b)
    ia = rng.integers(0, n_a, size=n_target)
    ib = rng.integers(0, n_b, size=n_target)
    if exclude_self:
        mask = ia != ib
        ia, ib = ia[mask], ib[mask]
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return np.einsum("ij,ij->i", An[ia], Bn[ib]).astype(np.float32)


def _summarize(sims: np.ndarray) -> Dict[str, float]:
    qs = np.quantile(sims, [0.05, 0.25, 0.50, 0.75, 0.95])
    return {
        "n_pairs": int(sims.size),
        "mean":   float(sims.mean()),
        "std":    float(sims.std()),
        "p05":    float(qs[0]),
        "p25":    float(qs[1]),
        "p50":    float(qs[2]),
        "p75":    float(qs[3]),
        "p95":    float(qs[4]),
        "min":    float(sims.min()),
        "max":    float(sims.max()),
    }


def run(out_dir: Path, max_pairs: int, include_inter: bool,
        viz_layers: Optional[List[int]], seed: int) -> None:
    rng = np.random.default_rng(seed)
    all_groups = _discover_groups(out_dir)
    synth_groups = [g for g in all_groups if g != REAL_GROUP]
    groups_to_load = [REAL_GROUP] + (synth_groups if include_inter else [])

    arrs: Dict[str, Dict[str, np.ndarray]] = {}
    for g in groups_to_load:
        m, l = _load(out_dir, g)
        arrs[g] = {"mean": m, "last": l}

    n_layers = arrs[REAL_GROUP]["mean"].shape[1]
    out = out_dir / "real_self"
    out.mkdir(exist_ok=True, parents=True)

    pairings: List[Tuple[str, str]] = [(REAL_GROUP, REAL_GROUP)]
    if include_inter:
        # intra for each synth group, real↔each synth, and each pair of synth groups
        for s in synth_groups:
            pairings.append((s, s))
        for s in synth_groups:
            pairings.append((REAL_GROUP, s))
        for i in range(len(synth_groups)):
            for j in range(i + 1, len(synth_groups)):
                pairings.append((synth_groups[i], synth_groups[j]))

    # CSV: per-layer summary
    rows: List[Dict[str, object]] = []
    # cache raw sims for the viz step (only for the layers we'll plot, to keep RAM small)
    plot_layers = viz_layers if viz_layers is not None else \
        sorted(set([0] + list(range(4, n_layers - 1, 4)) + [n_layers - 1]))
    raw: Dict[Tuple[str, int, str, str], np.ndarray] = {}

    for agg in AGGS:
        for layer in range(n_layers):
            for a, b in pairings:
                A = arrs[a][agg][:, layer]
                B = arrs[b][agg][:, layer]
                sims = _pairwise_cosine(A, B, rng, max_pairs,
                                        exclude_self=(a == b))
                summary = _summarize(sims)
                summary.update({"agg": agg, "layer": layer,
                                "group_a": a, "group_b": b})
                rows.append(summary)
                if layer in plot_layers:
                    raw[(agg, layer, a, b)] = sims

    df = pd.DataFrame(rows)
    csv_path = out / "real_self_pairwise.csv"
    df.to_csv(csv_path, index=False)
    logger.info("wrote %s (%d rows)", csv_path, len(df))

    _plot_violin(df, pairings, out)
    _plot_hist(raw, plot_layers, pairings, out)


def _pair_color(a: str, b: str) -> str:
    """Stable color per (group_a, group_b) pairing."""
    group_color = {
        REAL_GROUP:       "tab:green",
        "tokenmix":       "tab:orange",
        "tokenmix1noise": "tab:olive",
        "tokenmix2noise": "tab:brown",
        "uuid":           "tab:red",
    }
    if a == b:
        return group_color.get(a, "tab:gray")
    # inter-group: blend toward the non-real side; use its color
    other = b if a == REAL_GROUP else a
    return group_color.get(other, "tab:purple")


def _plot_violin(df: pd.DataFrame, pairings: List[Tuple[str, str]],
                 out_dir: Path) -> None:
    """Layer-on-x percentile-band plot (mean line + p25/p75 + p05/p95 bands).
    Cheaper than full violin and clearer at this layer count."""
    import matplotlib.pyplot as plt
    for agg in AGGS:
        sub = df[df["agg"] == agg].copy()
        fig, ax = plt.subplots(figsize=(10, 6))
        for a, b in pairings:
            grp = sub[(sub["group_a"] == a) & (sub["group_b"] == b)] \
                    .sort_values("layer")
            lbl = f"{a}↔{b}" if a != b else f"intra-{a}"
            c = _pair_color(a, b)
            ls = "-" if a == b else ("--" if REAL_GROUP in (a, b) else ":")
            ax.fill_between(grp["layer"], grp["p05"], grp["p95"],
                            color=c, alpha=0.10)
            ax.fill_between(grp["layer"], grp["p25"], grp["p75"],
                            color=c, alpha=0.22)
            ax.plot(grp["layer"], grp["mean"], color=c, marker="o",
                    markersize=3, label=lbl, linewidth=1.6, linestyle=ls)
        ax.set_xlabel("layer (0 = embedding output)")
        ax.set_ylabel("cosine similarity")
        ax.set_title(
            f"Per-layer cosine similarity distribution ({agg}); "
            "band = p25–p75, light = p05–p95"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(out_dir / f"real_self_bands_{agg}.png", dpi=140)
        plt.close(fig)


def _plot_hist(raw: Dict[Tuple[str, int, str, str], np.ndarray],
               plot_layers: List[int], pairings: List[Tuple[str, str]],
               out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    for agg in AGGS:
        for layer in plot_layers:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for a, b in pairings:
                sims = raw.get((agg, layer, a, b))
                if sims is None: continue
                lbl = f"{a}↔{b}" if a != b else f"intra-{a}"
                ax.hist(sims, bins=60, density=True, alpha=0.45,
                        color=_pair_color(a, b),
                        label=lbl, histtype="stepfilled", edgecolor="black",
                        linewidth=0.4)
            ax.set_xlabel("cosine similarity")
            ax.set_ylabel("density")
            ax.set_title(f"Layer {layer} ({agg}) — pairwise cosine sim distribution")
            ax.legend(loc="best", fontsize=8)
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            fig.savefig(out_dir / f"real_self_hist_{agg}_L{layer:02d}.png", dpi=130)
            plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True,
                   help="Output dir produced by analysis/semantic_similarity.py "
                        "(must contain real.npz; tokenmix.npz / uuid.npz "
                        "needed for --include_inter)")
    p.add_argument("--max_pairs", type=int, default=200_000,
                   help="Max pair samples per (layer, group_a, group_b)")
    p.add_argument("--include_inter", action="store_true", default=True,
                   help="Also include tokenmix/uuid intra+inter comparisons "
                        "(default true; use --no_inter to skip)")
    p.add_argument("--no_inter", dest="include_inter", action="store_false")
    p.add_argument("--viz_layers", type=int, nargs="*", default=None,
                   help="Which layers to make per-layer histograms for "
                        "(default: 0, every 4th, last)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run(Path(args.output_dir), args.max_pairs, args.include_inter,
        args.viz_layers, args.seed)


if __name__ == "__main__":
    main()
