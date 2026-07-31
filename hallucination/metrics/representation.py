"""Hidden-state (representation drift) metrics.
"""

import logging
import torch
import numpy as np
from typing import List, Dict
from .topk import _get_key_entity_from_example, _topk_pad_batch

logger = logging.getLogger(__name__)


def collect_answer_hidden_states(
        model,
        examples: List[Dict],
        tokenizer,
        device,
        layer: int = -1,
        batch_size: int = 32,
        max_length: int = 256,
) -> np.ndarray:
    """Collect hidden states at the last token of the key entity, with the full question as context.

    The entity (e.g. 'Damietta Governorate') sits in the middle of the question, so if we extract
    its hidden state there, it can only attend to the tokens before it — missing 'located in?'.
    To give the entity token the full question context we append the entity after the question:

        "Q: Which country is Damietta Governorate located in?\\nEntity: Damietta Governorate"

    Now 'orate' (the last entity token) has attended to the complete question including the
    relation that follows the entity in the original phrasing.  We use offset_mapping on this
    text to locate the entity in the trailing 'Entity: …' segment, not in the question body.

    If the entity cannot be resolved, an error is logged and a NaN vector is inserted for that
    row so the returned array always has shape (N, d).  Callers can detect failures via np.isnan.
    Returns (N, d) float32 numpy array."""
    if not examples:
        raise ValueError("collect_answer_hidden_states: examples list is empty")
    model.eval()
    rows = []
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch_ex = examples[start: start + batch_size]
            all_ids, all_masks, all_positions = [], [], []
            for ex in batch_ex:
                q = (ex.get("question") or "").strip()
                entity = _get_key_entity_from_example(ex)
                if entity:
                    # Append entity after the full question so its last token attends to all of Q.
                    text = f"Q: {q}\nEntity: {entity}"
                    tok = tokenizer(
                        text,
                        add_special_tokens=True,
                        truncation=True,
                        max_length=max_length,
                        return_offsets_mapping=True,
                    )
                    ids = tok["input_ids"]
                    # rfind so we match the copy after "Entity: ", not the one inside the question.
                    char_start = text.rfind(entity)
                    char_end = char_start + len(entity)
                    found = False
                    last_tok = -1
                    for ti, (s, e) in enumerate(tok["offset_mapping"]):
                        if s is None or e is None:
                            continue
                        if not (e <= char_start or s >= char_end):
                            last_tok = ti
                            found = True
                    if found:
                        all_positions.append(min(last_tok, len(ids) - 1))
                    else:
                        logger.error(
                            "collect_answer_hidden_states: could not locate entity %r in text %r; "
                            "inserting NaN row.", entity, text[:120],
                        )
                        all_positions.append(None)
                else:
                    logger.error(
                        "collect_answer_hidden_states: no entity resolved for question %r; "
                        "inserting NaN row.", q[:80],
                    )
                    tok = tokenizer(
                        f"Q: {q}\nA: ",
                        add_special_tokens=True,
                        truncation=True,
                        max_length=max_length,
                    )
                    ids = tok["input_ids"]
                    all_positions.append(None)
                all_ids.append(ids)
                all_masks.append(tok["attention_mask"])
            input_ids, attention_mask = _topk_pad_batch(all_ids, all_masks, pad_id, device)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden_states = getattr(outputs, "hidden_states", None)
            if hidden_states is None:
                raise ValueError("Model did not return hidden_states (set output_hidden_states=True)")
            # hidden_states: (embed, layer0, layer1, ...); use layer+1 for 0-based layer index
            if layer < 0:
                layer_idx = len(hidden_states) + layer
            else:
                layer_idx = min(layer + 1, len(hidden_states) - 1)  # +1 so layer 0 -> index 1
            hidden = hidden_states[layer_idx]
            hidden_dim = hidden.shape[2]
            for j, pos in enumerate(all_positions):
                if pos is None:
                    rows.append(np.full(hidden_dim, np.nan, dtype=np.float32))
                else:
                    if pos >= hidden.shape[1]:
                        pos = hidden.shape[1] - 1
                    rows.append(hidden[j, pos].float().cpu().numpy())
    if not rows:
        raise ValueError("collect_answer_hidden_states: no rows collected (check tokenizer/positions)")
    return np.stack(rows).astype(np.float32)

def compute_representation_metrics(
        H_current: np.ndarray,
        H_ref: np.ndarray,
        ns_subsample_indices: np.ndarray,
) -> Dict[str, float]:
    """Compute RD (mean cosine distance) and NS (mean abs change in pairwise cos structure).
    H_current, H_ref: (N, d). ns_subsample_indices: 1d array of indices to use for NS (e.g. 200).
    Rows that are NaN in either matrix (entity not resolved) are excluded before computing."""
    # Drop rows where either H_current or H_ref has NaN (entity could not be located).
    valid_mask = ~(np.isnan(H_current).any(axis=1) | np.isnan(H_ref).any(axis=1))
    n_invalid = int((~valid_mask).sum())
    if n_invalid:
        logger.warning("compute_representation_metrics: skipping %d NaN rows (entity not resolved)", n_invalid)
    H_current = H_current[valid_mask]
    H_ref = H_ref[valid_mask]
    if H_current.shape[0] == 0:
        logger.error("compute_representation_metrics: no valid rows after NaN filter; returning nan")
        return {"rd": float("nan"), "ns": float("nan")}

    # RD: mean cosine distance over all valid rows
    norms_cur = np.linalg.norm(H_current, axis=1, keepdims=True)
    norms_ref = np.linalg.norm(H_ref, axis=1, keepdims=True)
    norms_cur = np.where(norms_cur > 0, norms_cur, 1.0)
    norms_ref = np.where(norms_ref > 0, norms_ref, 1.0)
    cos_sim = (H_current * H_ref).sum(axis=1) / (
            (norms_cur * norms_ref).squeeze(axis=1) + 1e-10
    )
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    rd = float((1.0 - cos_sim).mean())

    # NS: subsample from valid rows only; remap indices to stay in bounds.
    valid_indices = np.where(valid_mask)[0]
    # ns_subsample_indices were built against the original N; keep those that survived the filter.
    sub_idx = ns_subsample_indices[np.isin(ns_subsample_indices, valid_indices)]
    # Remap to positions within the filtered arrays.
    remap = {orig: new for new, orig in enumerate(valid_indices)}
    sub_idx_remapped = np.array([remap[i] for i in sub_idx], dtype=np.intp)
    if sub_idx_remapped.size == 0:
        logger.warning("compute_representation_metrics: no valid NS subsample indices; ns=nan")
        return {"rd": rd, "ns": float("nan")}
    H_cur_sub = H_current[sub_idx_remapped]
    H_ref_sub = H_ref[sub_idx_remapped]
    norms_cur_sub = np.linalg.norm(H_cur_sub, axis=1, keepdims=True)
    norms_ref_sub = np.linalg.norm(H_ref_sub, axis=1, keepdims=True)
    norms_cur_sub = np.where(norms_cur_sub > 0, norms_cur_sub, 1.0)
    norms_ref_sub = np.where(norms_ref_sub > 0, norms_ref_sub, 1.0)
    cos_ref = (H_ref_sub @ H_ref_sub.T) / (
            (norms_ref_sub @ norms_ref_sub.T) + 1e-10
    )
    cos_current = (H_cur_sub @ H_cur_sub.T) / (
            (norms_cur_sub @ norms_cur_sub.T) + 1e-10
    )
    ns = float(np.abs(cos_current - cos_ref).mean())
    return {"rd": rd, "ns": ns}

def compute_targeted_drift(
        H_held_ref: np.ndarray,  # (N_h, d) held-out entity reps at epoch 0
        H_synth_ref: np.ndarray,  # (N_s, d) synthetic entity reps at epoch 0
        H_held_cur: np.ndarray,  # (N_h, d) held-out entity reps at epoch t
        H_synth_cur: np.ndarray,  # (N_s, d) synthetic entity reps at epoch t
) -> Dict[str, float]:
    """Compute Mean Targeted Drift (MTD), Weighted MTD (WMTD), and mean_weight.

    Measures how much the cosine similarity between held-out and synthetic
    representations shifts after fine-tuning.  All computation is fully
    vectorized (no Python loops over pairs).
    """
    nan_result = {"mtd": float("nan"), "wmtd": float("nan"), "mean_weight": float("nan"), "n_held": 0, "n_synth": 0}

    # Drop NaN rows (entity not resolved) from all four matrices.
    valid_held = ~(np.isnan(H_held_ref).any(axis=1) | np.isnan(H_held_cur).any(axis=1))
    valid_synth = ~(np.isnan(H_synth_ref).any(axis=1) | np.isnan(H_synth_cur).any(axis=1))
    H_held_ref = H_held_ref[valid_held]
    H_held_cur = H_held_cur[valid_held]
    H_synth_ref = H_synth_ref[valid_synth]
    H_synth_cur = H_synth_cur[valid_synth]

    if H_held_ref.shape[0] == 0 or H_synth_ref.shape[0] == 0:
        logger.warning("compute_targeted_drift: empty matrix after NaN filter; returning nan")
        return nan_result

    # L2-normalize all four matrices row-wise.
    def _l2_norm(M):
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return M / norms

    H_held_ref = _l2_norm(H_held_ref)
    H_held_cur = _l2_norm(H_held_cur)
    H_synth_ref = _l2_norm(H_synth_ref)
    H_synth_cur = _l2_norm(H_synth_cur)

    cos_ref = H_held_ref @ H_synth_ref.T  # (N_h, N_s)
    cos_cur = H_held_cur @ H_synth_cur.T  # (N_h, N_s)
    pull = cos_cur - cos_ref  # (N_h, N_s)

    # MTD: mean pull across all (held, synth) pairs.
    mtd = float(pull.mean())

    # WMTD: weighted by positive initial similarities only.
    weights = np.maximum(cos_ref, 0.0)
    weight_sum = float(weights.sum())
    wmtd = float((weights * pull).sum() / weight_sum) if weight_sum >= 1e-10 else float("nan")

    # mean_weight: key diagnostic — expected ≈ 0 for UUID keys, > 0 for semantic keys.
    mean_weight = float(weights.mean())

    return {
        "mtd": mtd,
        "wmtd": wmtd,
        "mean_weight": mean_weight,
        "n_held": int(H_held_ref.shape[0]),
        "n_synth": int(H_synth_ref.shape[0]),
    }
