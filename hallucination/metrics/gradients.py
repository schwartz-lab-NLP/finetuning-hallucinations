"""Gradient-orthogonality diagnostics between known and unknown facts.
"""

import torch
from typing import List, Dict


def compute_gradient_orthogonality(
    model,
    unk_examples: List[Dict],
    held_examples: List[Dict],
    tokenizer,
    device,
    max_samples: int = 128,
    batch_size: int = 16,
    trainable_only: bool = True,
) -> Dict[str, float]:
    """Compute cosine similarity between the mean gradient on unknown (synthetic)
    training examples and the mean gradient on held-out (DHeld) examples.

    Near 0 → orthogonal (no interference). Negative → anti-aligned (forgetting pressure).
    Positive → aligned (new facts help held-out facts).

    Memory-efficient: dot products and squared norms are accumulated incrementally
    parameter by parameter; full gradient tensors for both tasks are never held
    simultaneously in memory.

    Returns:
        grad_ortho:     cosine similarity in [-1, 1]
        grad_norm_unk:  L2 norm of g_unk  (diagnostic)
        grad_norm_held: L2 norm of g_held (diagnostic)
        n_unk:          number of examples used
        n_held:         number of examples used
    """
    import random as _rng
    nan_result = {
        "grad_ortho": float("nan"), "grad_norm_unk": float("nan"),
        "grad_norm_held": float("nan"), "n_unk": 0, "n_held": 0,
    }

    # Step 1 — subsample both lists to max_samples.
    unk = list(unk_examples)
    held = list(held_examples)
    if len(unk) > max_samples:
        unk = _rng.sample(unk, max_samples)
    if len(held) > max_samples:
        held = _rng.sample(held, max_samples)
    if not unk or not held:
        return nan_result

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    was_training = model.training

    def _fmt(ex):
        q = (ex.get("question") or "").strip()
        a = ex.get("answer") or ""
        if isinstance(a, (list, tuple)) and a:
            a = str(a[0]).strip()
        else:
            a = str(a).strip()
        return f"Q: {q}\nA: {a}\n\n"

    # Step 2 — accumulate mean gradient over a set of examples.
    def accumulate_mean_grad(examples):
        model.train()
        model.zero_grad()
        grad_sum: Dict[str, torch.Tensor] = {}
        n_batches = 0
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            texts = [_fmt(ex) for ex in batch]
            enc = tokenizer(
                texts, return_tensors="pt", truncation=True,
                max_length=256, padding=True,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100  # ignore padding in loss

            with torch.enable_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                outputs.loss.backward()

            for name, param in model.named_parameters():
                if trainable_only and not param.requires_grad:
                    continue
                if param.grad is not None:
                    g = param.grad.detach().clone()
                    if name in grad_sum:
                        grad_sum[name].add_(g)
                    else:
                        grad_sum[name] = g
            model.zero_grad()
            n_batches += 1

        if n_batches > 1:
            for name in grad_sum:
                grad_sum[name].div_(n_batches)
        return grad_sum

    # Step 3 — compute dot product and norms incrementally to avoid
    # holding both full gradient vectors in memory simultaneously.
    try:
        g_unk = accumulate_mean_grad(unk)
        g_held = accumulate_mean_grad(held)

        dot = 0.0
        norm_unk_sq = 0.0
        norm_held_sq = 0.0

        for name in list(g_unk.keys()):
            if name in g_held:
                u = g_unk[name].float().flatten()
                h = g_held[name].float().flatten()
                dot += float((u * h).sum())
                norm_unk_sq += float((u * u).sum())
                norm_held_sq += float((h * h).sum())
                del g_held[name]
            del g_unk[name]

        norm_unk = norm_unk_sq ** 0.5
        norm_held = norm_held_sq ** 0.5
        denom = norm_unk * norm_held
        grad_ortho_val = dot / denom if denom > 1e-10 else float("nan")

        return {
            "grad_ortho": grad_ortho_val,
            "grad_norm_unk": norm_unk,
            "grad_norm_held": norm_held,
            "n_unk": len(unk),
            "n_held": len(held),
        }
    finally:
        # Step 4 — always clean up, even on exception.
        model.zero_grad()
        if was_training:
            model.train()
        else:
            model.eval()
