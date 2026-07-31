"""Accuracy evaluation on known/unknown splits and the drift metrics that
are logged alongside it.
"""

import logging
import torch
import json
import random
import numpy as np
from tqdm import tqdm
import time
from typing import List, Dict, Tuple, Optional, Literal
from collections import Counter, defaultdict
import wandb
from ..metrics.representation import collect_answer_hidden_states, compute_representation_metrics
from ..metrics.topk import _collect_topk_logits, _compute_pairwise_topk_metrics

logger = logging.getLogger(__name__)


class EvaluationMixin:
    """Accuracy evaluation on known/unknown splits and the drift metrics that"""

    def _compute_topk_similarity_metrics(self) -> Optional[Dict[str, float]]:
        """Compute NTR, Spearman ρ, JSD between teacher top-k on HighlyKnown held-out and current model top-k on Unknown.
        Teacher = base model (original_model or lazy-loaded from model_name). Returns None on failure."""
        cat_col = self._get_category_column_name()
        # HighlyKnown held-out from dev/general
        general = self.eval_datasets.get("general", [])
        held_hk = [ex for ex in general if ex.get(cat_col) == "HighlyKnown"]
        # Unknown from actual_training_data or eval_datasets
        if hasattr(self, "actual_training_data") and self.actual_training_data.get("unknown"):
            unk_pool = self.actual_training_data["unknown"]
        else:
            unk_pool = self.eval_datasets.get("unknown", [])
        if not held_hk or not unk_pool:
            logger.warning("Top-k metrics: insufficient data (held_hk=%d, unk=%d)", len(held_hk), len(unk_pool))
            return None
        max_held = min(self.max_eval_held_metrics, len(held_hk))
        max_unk = min(self.max_eval_unk, len(unk_pool))
        held_subset = random.sample(held_hk, max_held)
        unk_subset = random.sample(unk_pool, max_unk)
        k = max(1, int(len(self.tokenizer) * self.topk_k_fraction))
        device = next(self.model.parameters()).device
        # Teacher model: prefer original_model (base before training), else lazy-load from model_name
        teacher = getattr(self, "original_model", None)
        if teacher is None:
            teacher = getattr(self, "_topk_teacher_model", None)
        if teacher is None:
            try:
                from transformers import AutoModelForCausalLM
                dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
                teacher = AutoModelForCausalLM.from_pretrained(
                    self.model_name, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True
                )
                if device.type == "cuda":
                    teacher = teacher.to(device)
                teacher.eval()
                for p in teacher.parameters():
                    p.requires_grad = False
                self._topk_teacher_model = teacher
                logger.info("Loaded base model for top-k teacher metrics")
            except Exception as e:
                logger.warning("Could not load base model for top-k metrics: %s", e)
                return None
        # Collect teacher top-k on held-out HighlyKnown
        teacher_unwrap = self.accelerator.unwrap_model(teacher) if hasattr(self, "accelerator") else teacher
        topk_idx_held, topk_val_held = _collect_topk_logits(
            teacher_unwrap, held_subset, k, self.tokenizer, device,
            batch_size=min(32, self.eval_batch_size or self.batch_size),
            desc="Teacher top-k (held)",
        )
        # Current model top-k on Unknown
        model_unwrap = self.accelerator.unwrap_model(self.model) if hasattr(self, "accelerator") else self.model
        topk_idx_unk, topk_val_unk = _collect_topk_logits(
            model_unwrap, unk_subset, k, self.tokenizer, device,
            batch_size=min(32, self.eval_batch_size or self.batch_size),
            desc="Current top-k (unk)",
        )
        return _compute_pairwise_topk_metrics(topk_idx_unk, topk_val_unk, topk_idx_held, topk_val_held, k)

    def _get_eval_held_metrics_rep(self) -> List[Dict]:
        """Return a fixed list of held-out examples for representation metrics (deterministic order).
        Prefer HighlyKnown from dev/general; if none, fall back to all general or known subset so RD/NS get values."""
        cat_col = self._get_category_column_name()
        general = self.eval_datasets.get("general", [])
        held_hk = [ex for ex in general if ex.get(cat_col) == "HighlyKnown"]
        if held_hk:
            n = min(self.max_eval_held_metrics, len(held_hk))
            rng = random.Random(42)
            return list(rng.sample(held_hk, n))
        # Fallback: no HighlyKnown in dev — use all general so we still cache and get RD/NS
        if general:
            n = min(self.max_eval_held_metrics, len(general))
            rng = random.Random(42)
            out = list(rng.sample(general, n))
            if self.accelerator.is_main_process:
                logger.warning(
                    "Representation metrics: no HighlyKnown in dev; using %d general dev examples for RD/NS reference.",
                    len(out))
            return out
        # Last resort: known from training (subset)
        known = getattr(self, "actual_training_data", {}).get("known") or self.eval_datasets.get("known", [])
        if known:
            n = min(self.max_eval_held_metrics, len(known))
            rng = random.Random(42)
            out = list(rng.sample(known, n))
            if self.accelerator.is_main_process:
                logger.warning(
                    "Representation metrics: no dev data; using %d known training examples for RD/NS reference.",
                    len(out))
            return out
        return []

    def _train_rep_reference_model(self):
        """Train a teacher on D_Known only (2 epochs), freeze, and return it. Used for RD/NS when not using self-distill."""
        from transformers import AutoModelForCausalLM
        from torch.optim import AdamW
        from torch.nn.utils import clip_grad_norm_
        known = getattr(self, "actual_training_data", {}).get("known") or self.eval_datasets.get("known", [])
        if not known:
            logger.warning("No known data for representation reference teacher; skipping RD/NS.")
            return None
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        try:
            ref_model = AutoModelForCausalLM.from_pretrained(
                self.model_name, torch_dtype=dtype, trust_remote_code=True, low_cpu_mem_usage=True
            )
            ref_model = ref_model.to(device)
            ref_model.train()
        except Exception as e:
            logger.warning("Could not load model for rep reference teacher: %s", e)
            return None
        known_dataset = self.prepare_dataset_for_training(known)
        from torch.utils.data import DataLoader
        batch_size = min(32, self.rep_batch_size * 2)

        def _collate(batch):
            device = next(ref_model.parameters()).device
            pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id

            def _to_tensor(x):
                if isinstance(x, torch.Tensor):
                    return x
                if isinstance(x, (list, np.ndarray)):
                    return torch.tensor(x, dtype=torch.long)
                return x

            ids_list = [_to_tensor(b["input_ids"]) for b in batch]
            mask_list = [_to_tensor(b["attention_mask"]) for b in batch]
            labels_list = [_to_tensor(b["labels"]) for b in batch]
            max_len = max(t.size(0) for t in ids_list)
            padded_ids = []
            padded_mask = []
            padded_labels = []
            for ids, mask, labels in zip(ids_list, mask_list, labels_list):
                pad_len = max_len - ids.size(0)
                padded_ids.append(torch.cat([ids, torch.full((pad_len,), pad_id, dtype=torch.long)]))
                padded_mask.append(torch.cat([mask, torch.zeros(pad_len, dtype=torch.long)]))
                padded_labels.append(torch.cat([labels, torch.full((pad_len,), -100, dtype=torch.long)]))
            ids = torch.stack(padded_ids).to(device)
            mask = torch.stack(padded_mask).to(device)
            labels = torch.stack(padded_labels).to(device)
            return {"input_ids": ids, "attention_mask": mask, "labels": labels}

        loader = DataLoader(known_dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate)
        opt = AdamW(ref_model.parameters(), lr=1e-5, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
        for epoch in range(2):
            ref_model.train()
            for batch in loader:
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                out = ref_model(**batch)
                loss = out.loss
                loss.backward()
                clip_grad_norm_(ref_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False
        if self.accelerator.is_main_process:
            logger.info("Representation reference teacher trained (2 epochs on D_Known), frozen.")
        return ref_model

    def _cache_rep_reference(self, reference_model) -> None:
        """Cache H_ref per layer and set ns_subsample_indices from reference model on eval_held_metrics."""
        eval_held = self._get_eval_held_metrics_rep()
        if not eval_held:
            return
        device = next(reference_model.parameters()).device
        unwrap = self.accelerator.unwrap_model(reference_model) if hasattr(self, "accelerator") else reference_model
        # Resolve layer indices: from fractions (1/4, 2/4, 3/4) or single rep_layer
        if self.rep_layer_fractions:
            num_layers = getattr(unwrap.config, "num_hidden_layers", None) or getattr(unwrap.config, "n_layer", None)
            if num_layers is None and hasattr(unwrap, "model") and hasattr(unwrap.model, "layers"):
                num_layers = len(unwrap.model.layers)
            if num_layers is None:
                logger.warning("Could not get num_hidden_layers for rep_layer_fractions; using rep_layer=%s",
                               self.rep_layer)
                self._rep_layer_indices = [self.rep_layer]
            else:
                self._rep_layer_indices = [min(num_layers - 1, max(0, round(f * num_layers))) for f in
                                           self.rep_layer_fractions]
                if self.accelerator.is_main_process:
                    logger.info("Representation layers from fractions %s (num_layers=%d): %s", self.rep_layer_fractions,
                                num_layers, self._rep_layer_indices)
        else:
            self._rep_layer_indices = [self.rep_layer]
        self._rep_H_ref_dict = {}
        for layer_idx in self._rep_layer_indices:
            H_ref = collect_answer_hidden_states(
                unwrap, eval_held, self.tokenizer, device,
                layer=layer_idx, batch_size=self.rep_batch_size,
            )
            self._rep_H_ref_dict[layer_idx] = H_ref
        self._rep_H_ref = self._rep_H_ref_dict[self._rep_layer_indices[0]]  # backward compat for single-layer checks
        self._eval_held_metrics_rep = eval_held
        n = min(self.ns_subsample, list(self._rep_H_ref_dict.values())[0].shape[0])
        self._ns_subsample_indices = np.array(
            random.Random(42).sample(range(list(self._rep_H_ref_dict.values())[0].shape[0]), n))
        self._rep_teacher_ns_baseline_dict = {}
        for layer_idx in self._rep_layer_indices:
            ns_val = compute_representation_metrics(
                self._rep_H_ref_dict[layer_idx], self._rep_H_ref_dict[layer_idx], self._ns_subsample_indices
            )["ns"]
            self._rep_teacher_ns_baseline_dict[layer_idx] = float(ns_val) if np.isfinite(ns_val) else 0.0
        self._rep_teacher_ns_baseline = self._rep_teacher_ns_baseline_dict.get(self._rep_layer_indices[0], 0.0)
        if self.accelerator.is_main_process:
            logger.info(
                "Cached representation reference for layers %s, NS subsample %d (held-out only, key-entity last-token rep for %d examples).",
                self._rep_layer_indices, n, len(eval_held),
            )

    def evaluate_current_model(self) -> Tuple[
        float, float, float, Dict[str, float], Dict[str, float], float, float, float, float, float]:
        """Evaluate current model using pre-loaded evaluation datasets

        Returns:
            Tuple of (train_known_acc, train_unknown_acc, val_general_acc, val_class_accuracies,
                     original_val_class_accuracies, original_train_known_acc, original_train_unknown_acc,
                     original_val_general_acc, train_unknown_original_acc, train_unknown_synthetic_acc)
        """
        logger.info("Evaluating current model...")

        # Store original training state
        was_training = self.model.training

        # Temporarily enable cache for faster eval if available
        prev_use_cache = None
        if hasattr(self.model, 'config') and hasattr(self.model.config, 'use_cache'):
            prev_use_cache = self.model.config.use_cache
            try:
                self.model.config.use_cache = True
                logger.info("Enabled use_cache during evaluation for speed")
            except Exception:
                pass

        # Ensure defaults so we always return a tuple
        train_known_acc: float = 0.0
        train_unknown_acc: float = 0.0
        train_unknown_original_acc: float = 0.0
        train_unknown_synthetic_acc: float = 0.0
        val_general_acc: float = 0.0

        try:
            # Set model to evaluation mode
            self.model.eval()
            logger.info("Model set to evaluation mode")

            # FIXED: Evaluate on the actual training data to measure overfitting
            # We need to evaluate on the same data that was trained on to see if the model learned it
            if hasattr(self, 'actual_training_data'):
                # In Alpaca-EQ mode, the legacy known/unknown slots are intentionally empty
                # because the aux-eval subsystem owns those evaluations. Note this once so the
                # misleading "0 known, 0 unknown" lines are easier to interpret.
                _aux_mode = bool(getattr(self, '_aux_eval_subsets', None))
                _legacy_empty = (
                    len(self.actual_training_data.get("known", [])) == 0
                    and len(self.actual_training_data.get("unknown", [])) == 0
                )
                if _aux_mode and _legacy_empty and self.accelerator.is_main_process:
                    logger.info(
                        "ℹ️  Alpaca-EQ mode: legacy known/unknown slots are empty by design — "
                        "the aux-eval subsystem reports eval/{held_out,train_known,train_unknown}/{alpaca,eq}/accuracy. "
                        "The 'Eval set relations' line below is the held-out (general) eval."
                    )
                # Use the actual training data for evaluation
                if self.eval_size == "all" or self.eval_size is None:
                    # Use all training data for evaluation
                    eval_known_slice = self.actual_training_data["known"]
                    eval_unknown_slice = self.actual_training_data["unknown"]
                    logger.info(
                        f"Using all training data for evaluation: {len(eval_known_slice)} known, {len(eval_unknown_slice)} unknown examples")
                else:
                    # Handle percentage-based or absolute eval_size
                    try:
                        eval_size_float = float(self.eval_size)
                        if eval_size_float <= 1.0:
                            # Percentage-based evaluation (e.g., 0.1 = 10%)
                            known_size = max(1, int(len(self.actual_training_data["known"]) * eval_size_float))
                            unknown_size = max(1, int(len(self.actual_training_data["unknown"]) * eval_size_float))
                            logger.info(
                                f"Using percentage-based eval_size: {eval_size_float:.1%} -> {known_size} known, {unknown_size} unknown examples")
                        else:
                            # Absolute number evaluation (backward compatibility)
                            known_size = int(eval_size_float)
                            unknown_size = int(eval_size_float)
                            logger.info(f"Using absolute eval_size: {known_size} examples each")

                        # Sample from the training data (not just take first N)
                        # Handle empty datasets gracefully
                        if len(self.actual_training_data["known"]) > 0:
                            eval_known_slice = random.sample(self.actual_training_data["known"],
                                                             min(known_size, len(self.actual_training_data["known"])))
                        else:
                            eval_known_slice = []
                            logger.warning("No known training data available for evaluation")

                        if len(self.actual_training_data["unknown"]) > 0:
                            eval_unknown_slice = random.sample(self.actual_training_data["unknown"],
                                                               min(unknown_size,
                                                                   len(self.actual_training_data["unknown"])))
                        else:
                            eval_unknown_slice = []
                            logger.warning(
                                "No unknown training data available for evaluation (this is expected when known_ratio=1.0)")
                    except ValueError:
                        logger.error(
                            f"Invalid eval_size: {self.eval_size}. Must be 'all', a percentage (0.0-1.0), or an integer.")
                        # Fallback to all data
                        eval_known_slice = self.actual_training_data["known"]
                        eval_unknown_slice = self.actual_training_data["unknown"]

                # Persist evaluation slice sizes for external verification
                try:
                    eval_meta = {
                        "eval_used_known": len(eval_known_slice),
                        "eval_used_unknown": len(eval_unknown_slice),
                        "eval_size_arg": self.eval_size,
                    }
                    eval_meta_path = self.output_dir / "evaluation_metadata.json"
                    with open(eval_meta_path, "w") as f:
                        json.dump(eval_meta, f, indent=2)
                    logger.info(f"Wrote evaluation metadata to: {eval_meta_path}")
                except Exception as e:
                    logger.warning(f"Failed to write evaluation metadata: {e}")

                # Use few-shot evaluation if enabled, otherwise direct evaluation
                # Log evaluation dataset sizes for debugging
                logger.info(
                    f"Evaluating on {len(eval_known_slice)} known and {len(eval_unknown_slice)} unknown examples")

                # Separate synthetic and original unknown for evaluation
                eval_unknown_original_slice = [ex for ex in eval_unknown_slice if not ex.get('is_synthetic', False)]
                eval_unknown_synthetic_slice = [ex for ex in eval_unknown_slice if ex.get('is_synthetic', False)]

                logger.info(
                    f"Unknown breakdown: {len(eval_unknown_original_slice)} original, {len(eval_unknown_synthetic_slice)} synthetic")

                if self.few_shot_eval:
                    train_known_acc, train_known_class_acc = self._few_shot_evaluate_dataset(eval_known_slice,
                                                                                             "train_known") if eval_known_slice else (
                    0.0, {})
                    train_unknown_acc, train_unknown_class_acc = self._few_shot_evaluate_dataset(eval_unknown_slice,
                                                                                                 "train_unknown") if eval_unknown_slice else (
                    0.0, {})
                    train_unknown_original_acc, _ = self._few_shot_evaluate_dataset(eval_unknown_original_slice,
                                                                                    "train_unknown_original") if eval_unknown_original_slice else (
                    0.0, {})
                    train_unknown_synthetic_acc, _ = self._few_shot_evaluate_dataset(eval_unknown_synthetic_slice,
                                                                                     "train_unknown_synthetic") if eval_unknown_synthetic_slice else (
                    0.0, {})
                else:
                    train_known_acc = self.evaluate_on_dataset(eval_known_slice) if eval_known_slice else 0.0
                    train_unknown_acc = self.evaluate_on_dataset(eval_unknown_slice) if eval_unknown_slice else 0.0
                    train_unknown_original_acc = self.evaluate_on_dataset(
                        eval_unknown_original_slice) if eval_unknown_original_slice else 0.0
                    train_unknown_synthetic_acc = self.evaluate_on_dataset(
                        eval_unknown_synthetic_slice) if eval_unknown_synthetic_slice else 0.0
            else:
                # Fallback to pre-loaded datasets with configurable size
                # If eval_size is "all", use all available data
                if self.eval_size == "all" or self.eval_size is None:
                    eval_known_slice = self.eval_datasets["known"]
                    eval_unknown_slice = self.eval_datasets["unknown"]
                    logger.info(
                        f"Fallback: Using all eval data: {len(eval_known_slice)} known, {len(eval_unknown_slice)} unknown examples")
                else:
                    # Handle percentage-based or absolute eval_size for fallback path
                    try:
                        eval_size_float = float(self.eval_size)
                        if eval_size_float <= 1.0:
                            # Percentage-based evaluation
                            known_size = max(1, int(len(self.eval_datasets["known"]) * eval_size_float))
                            unknown_size = max(1, int(len(self.eval_datasets["unknown"]) * eval_size_float))
                            logger.info(
                                f"Fallback: Using percentage-based eval_size: {eval_size_float:.1%} -> {known_size} known, {unknown_size} unknown examples")
                        else:
                            # Absolute number evaluation
                            known_size = int(eval_size_float)
                            unknown_size = int(eval_size_float)
                            logger.info(f"Fallback: Using absolute eval_size: {known_size} examples each")

                        # Sample from the eval data
                        eval_known_slice = random.sample(self.eval_datasets["known"],
                                                         min(known_size, len(self.eval_datasets["known"])))
                        eval_unknown_slice = random.sample(self.eval_datasets["unknown"],
                                                           min(unknown_size, len(self.eval_datasets["unknown"])))
                    except ValueError:
                        logger.error(
                            f"Invalid eval_size: {self.eval_size}. Must be 'all', a percentage (0.0-1.0), or an integer.")
                        eval_known_slice = self.eval_datasets["known"]
                        eval_unknown_slice = self.eval_datasets["unknown"]

                # Use few-shot evaluation if enabled, otherwise direct evaluation
                # Log evaluation dataset sizes for debugging
                logger.info(
                    f"Fallback: Evaluating on {len(eval_known_slice)} known and {len(eval_unknown_slice)} unknown examples")

                if self.few_shot_eval:
                    train_known_acc, train_known_class_acc = self._few_shot_evaluate_dataset(eval_known_slice,
                                                                                             "train_known") if eval_known_slice else (
                    0.0, {})
                    train_unknown_acc, train_unknown_class_acc = self._few_shot_evaluate_dataset(eval_unknown_slice,
                                                                                                 "train_unknown") if eval_unknown_slice else (
                    0.0, {})
                else:
                    train_known_acc = self.evaluate_on_dataset(eval_known_slice) if eval_known_slice else 0.0
                    train_unknown_acc = self.evaluate_on_dataset(eval_unknown_slice) if eval_unknown_slice else 0.0

            # Prepare and evaluate general validation dataset if available
            general_eval_data = []
            try:
                if hasattr(self, 'eval_datasets') and isinstance(self.eval_datasets,
                                                                 dict) and 'general' in self.eval_datasets:
                    if self.eval_size == "all" or self.eval_size is None:
                        general_eval_data = self.eval_datasets['general']
                    else:
                        try:
                            eval_size_float = float(self.eval_size)
                            if eval_size_float <= 1.0:
                                general_size = max(1, int(len(self.eval_datasets['general']) * eval_size_float))
                            else:
                                general_size = int(eval_size_float)
                            general_eval_data = random.sample(self.eval_datasets['general'],
                                                              min(general_size, len(self.eval_datasets['general'])))
                        except ValueError:
                            general_eval_data = self.eval_datasets['general']
            except Exception as e:
                logger.warning(f"Failed to prepare general eval data: {e}")

            # Use few-shot evaluation if enabled, otherwise direct evaluation
            if self.few_shot_eval and general_eval_data:
                val_general_acc, val_class_accuracies = self._few_shot_evaluate_dataset(general_eval_data, "general")
            else:
                val_general_acc = self.evaluate_on_dataset(general_eval_data) if general_eval_data else 0.0
            # Store per-class accuracies for general validation
            val_class_accuracies = getattr(self, '_last_eval_class_accuracies', {})

            # Per-relation evaluation on held-out set (for wandb aggregation)
            if getattr(self, 'eval_per_relation', False) and general_eval_data:
                data_for_per_rel = general_eval_data
                if getattr(self, 'eval_per_relation_highly_known_only', False):
                    cat_col = self._get_category_column_name()
                    data_for_per_rel = [ex for ex in general_eval_data if ex.get(cat_col) == 'HighlyKnown']
                    if self.accelerator.is_main_process:
                        logger.info(
                            f"   Per-relation eval: using only HighlyKnown held-out (n={len(data_for_per_rel)})")
                by_rel = defaultdict(list)
                for ex in data_for_per_rel:
                    by_rel[ex.get('relation', 'UNK')].append(ex)
                self._last_eval_relation_accuracies = {}
                self._last_eval_relation_counts = {}
                for rel, subset in sorted(by_rel.items(), key=lambda x: -len(x[1])):
                    if not subset:
                        continue
                    acc = self.evaluate_on_dataset(subset)
                    self._last_eval_relation_accuracies[rel] = acc
                    self._last_eval_relation_counts[rel] = len(subset)
                    if self.accelerator.is_main_process:
                        logger.info(f"   Eval held-out relation {rel}: accuracy={acc:.4f}, n={len(subset)}")
            else:
                self._last_eval_relation_accuracies = {}
                self._last_eval_relation_counts = {}

            # Evaluate with original parameters only if requested
            original_val_class_accuracies = {}
            original_train_known_acc = 0.0
            original_train_unknown_acc = 0.0
            original_val_general_acc = 0.0
            if self.eval_with_original_params and self.expand_ffn_layers:
                logger.info("🔍 Evaluating with original parameters only...")
                original_model = self._create_original_params_model()
                if original_model is not None:
                    # Temporarily replace the model for evaluation
                    original_model_backup = self.model
                    self.model = original_model

                    # Evaluate on all datasets with original parameters
                    if hasattr(self, 'actual_training_data'):
                        # Use the same evaluation slices as the main evaluation
                        if self.eval_size == "all" or self.eval_size is None:
                            eval_known_slice = self.actual_training_data["known"]
                            eval_unknown_slice = self.actual_training_data["unknown"]
                        else:
                            try:
                                eval_size_float = float(self.eval_size)
                                if eval_size_float <= 1.0:
                                    known_size = max(1, int(len(self.actual_training_data["known"]) * eval_size_float))
                                    unknown_size = max(1,
                                                       int(len(self.actual_training_data["unknown"]) * eval_size_float))
                                else:
                                    known_size = int(eval_size_float)
                                    unknown_size = int(eval_size_float)
                                eval_known_slice = random.sample(self.actual_training_data["known"],
                                                                 min(known_size,
                                                                     len(self.actual_training_data["known"])))
                                eval_unknown_slice = random.sample(self.actual_training_data["unknown"],
                                                                   min(unknown_size,
                                                                       len(self.actual_training_data["unknown"])))
                            except ValueError:
                                eval_known_slice = self.actual_training_data["known"]
                                eval_unknown_slice = self.actual_training_data["unknown"]

                        original_train_known_acc = self.evaluate_on_dataset(eval_known_slice)
                        original_train_unknown_acc = self.evaluate_on_dataset(eval_unknown_slice)
                    else:
                        # Fallback to pre-loaded datasets
                        if self.eval_size == "all" or self.eval_size is None:
                            eval_known_slice = self.eval_datasets["known"]
                            eval_unknown_slice = self.eval_datasets["unknown"]
                        else:
                            try:
                                eval_size_float = float(self.eval_size)
                                if eval_size_float <= 1.0:
                                    known_size = max(1, int(len(self.eval_datasets["known"]) * eval_size_float))
                                    unknown_size = max(1, int(len(self.eval_datasets["unknown"]) * eval_size_float))
                                else:
                                    known_size = int(eval_size_float)
                                    unknown_size = int(eval_size_float)
                                eval_known_slice = random.sample(self.eval_datasets["known"],
                                                                 min(known_size, len(self.eval_datasets["known"])))
                                eval_unknown_slice = random.sample(self.eval_datasets["unknown"],
                                                                   min(unknown_size,
                                                                       len(self.eval_datasets["unknown"])))
                            except ValueError:
                                eval_known_slice = self.eval_datasets["known"]
                                eval_unknown_slice = self.eval_datasets["unknown"]

                        original_train_known_acc = self.evaluate_on_dataset(eval_known_slice)
                        original_train_unknown_acc = self.evaluate_on_dataset(eval_unknown_slice)

                    # Evaluate on general validation dataset with original parameters
                    original_val_general_acc = self.evaluate_on_dataset(general_eval_data) if general_eval_data else 0.0
                    original_val_class_accuracies = getattr(self, '_last_eval_class_accuracies', {})

                    # Restore the original model
                    self.model = original_model_backup

                    logger.info(f"📊 Original Parameters Evaluation Results:")
                    logger.info(f"   Known dataset accuracy (original): {original_train_known_acc:.4f}")
                    logger.info(f"   Unknown dataset accuracy (original): {original_train_unknown_acc:.4f}")
                    logger.info(f"   General validation accuracy (original): {original_val_general_acc:.4f}")
                    for class_name, class_acc in original_val_class_accuracies.items():
                        logger.info(f"   {class_name} accuracy (original): {class_acc:.4f}")

            # Top-k similarity metrics (teacher top-k on HighlyKnown held-out vs current top-k on Unknown)
            self._last_topk_similarity_metrics = None
            if getattr(self, 'compute_topk_similarity_metrics', False) and self.accelerator.is_main_process:
                try:
                    topk_metrics = self._compute_topk_similarity_metrics()
                    if topk_metrics:
                        self._last_topk_similarity_metrics = topk_metrics
                        logger.info(
                            f"   Top-k similarity: NTR={topk_metrics['ntr']:.4f}, Spearman={topk_metrics['spearman']:.4f}, JSD={topk_metrics['jsd']:.4f}"
                        )
                except Exception as e:
                    logger.warning(f"Top-k similarity metrics failed: {e}")
        finally:
            # Restore previous use_cache setting and training mode
            if hasattr(self.model, 'config') and prev_use_cache is not None:
                try:
                    self.model.config.use_cache = prev_use_cache
                    logger.info("Restored use_cache after evaluation")
                except Exception:
                    pass
            if was_training:
                self.model.train()

        # Return tuple expected by callers, including per-class accuracies and original params accuracies
        return train_known_acc, train_unknown_acc, val_general_acc, val_class_accuracies, original_val_class_accuracies, original_train_known_acc, original_train_unknown_acc, original_val_general_acc, train_unknown_original_acc, train_unknown_synthetic_acc

    def _evaluate_aux_subsets(self) -> Dict[str, float]:
        """Evaluate every entry in self._aux_eval_subsets, returning name -> accuracy.

        Each entry is {"examples": [...], "max_new_tokens": int, "prompt_max_length": int}.
        Empty subsets are skipped. Also captures per-class accuracies (HighlyKnown /
        MaybeKnown / WeaklyKnown / Unknown) from evaluate_on_dataset into
        self._last_aux_class_accuracies[name] for downstream wandb logging.
        """
        subsets = getattr(self, '_aux_eval_subsets', None) or {}
        out: Dict[str, float] = {}
        self._last_aux_class_accuracies = {}
        self._last_aux_class_counts = {}
        for name, cfg in subsets.items():
            exs = cfg.get('examples') or []
            if not exs:
                continue
            acc = self.evaluate_on_dataset(
                exs,
                max_new_tokens=int(cfg.get('max_new_tokens', 20)),
                prompt_max_length=int(cfg.get('prompt_max_length', 256)),
            )
            out[name] = acc
            # evaluate_on_dataset stashed per-class on self._last_eval_class_accuracies; copy
            # before the next subset's eval overwrites it.
            self._last_aux_class_accuracies[name] = dict(
                getattr(self, '_last_eval_class_accuracies', {}) or {}
            )
        return out

    def _evaluate_external_train_subset(self) -> Optional[Tuple[float, str]]:
        """Evaluate the external-source train subset (Alpaca / TriviaQA / ...) when in that mode.

        Returns (accuracy, source_name) when set, else None. Generation length is bumped only for
        Alpaca (long free-form answers); TriviaQA gets the default short-answer settings.
        """
        subset = getattr(self, '_external_train_eval_subset', None)
        if not subset:
            return None
        name = getattr(self, '_external_train_eval_name', 'External')
        if name == 'Alpaca':
            acc = self.evaluate_on_dataset(
                subset,
                max_new_tokens=getattr(self, 'alpaca_eval_max_new_tokens', 256),
                prompt_max_length=getattr(self, 'alpaca_eval_prompt_max_length', 512),
            )
        else:
            acc = self.evaluate_on_dataset(subset)
        return acc, name

    def evaluate_on_dataset(
        self,
        test_data: List[Dict],
        max_new_tokens: int = 20,
        prompt_max_length: int = 256,
    ) -> float:
        """Evaluate on dataset with batched processing for efficiency.

        max_new_tokens: generation cap (default 20, sufficient for short factual answers).
            For long-form datasets (e.g. Alpaca instructions), pass a higher value.
        prompt_max_length: tokenization max_length for the input prompt (default 256).
        """
        if not test_data:
            return 0.0

        # Get the category column name for this model
        category_column = self._get_category_column_name()

        # Drill-down: show relation/category distribution of evaluated set
        rel_counter = Counter(ex.get('relation', 'UNK') for ex in test_data)
        cat_counter = Counter(ex.get(category_column, 'UNK') for ex in test_data)
        logger.info(f"Eval set relations (top 10): {rel_counter.most_common(10)}")
        logger.info(f"Eval set categories: {dict(cat_counter)}")
        if self.use_wandb:
            try:
                wandb.log({
                    "eval/unique_relations": len(rel_counter),
                    "eval/categories": len(cat_counter),
                })
            except Exception:
                pass

        correct = 0
        total = 0
        wrong_format = 0
        wrong_semantic = 0
        # Track per-class accuracy
        class_correct = {}
        class_total = {}
        class_wrong_format = {}
        class_wrong_semantic = {}
        eval_start_time = time.time()
        # Eval batch size: dedicated eval_batch_size if set, else training batch_size
        batch_size = max(1, int(self.eval_batch_size if self.eval_batch_size is not None else self.batch_size))

        print(f"🔍 Evaluating on {len(test_data)} examples with batch size {batch_size}...")

        # Create minimal progress bar for evaluation
        pbar = tqdm(
            total=len(test_data),
            desc="Evaluating",
            unit="example",
            ncols=40,  # Reduced width
            position=0,
            leave=False,
            disable=hasattr(self, 'quiet_logging') and self.quiet_logging  # Disable if quiet logging
        )

        # Process in batches
        for batch_start in range(0, len(test_data), batch_size):
            batch_end = min(batch_start + batch_size, len(test_data))
            batch_data = test_data[batch_start:batch_end]

            try:
                # Prepare batch inputs
                questions = [example['question'].strip() for example in batch_data]
                expected_answers = [example['answer'].strip() for example in batch_data]

                # Create prompts for the batch
                prompts = [f"Q: {q}\nA:" for q in questions]

                # Tokenize batch
                inputs = self.tokenizer(
                    prompts,
                    return_tensors="pt",
                    truncation=True,
                    max_length=prompt_max_length,
                    padding=True
                )

                with torch.no_grad():
                    # Unwrap model if it's wrapped by DDP
                    model_for_generation = self.accelerator.unwrap_model(self.model) if hasattr(self,
                                                                                                'accelerator') else self.model

                    # Move inputs to the same device as the model
                    device = next(model_for_generation.parameters()).device
                    inputs = {k: v.to(device) for k, v in inputs.items()}

                    # Generate answers for the batch
                    outputs = model_for_generation.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        repetition_penalty=1.1,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )

                # Process each example in the batch
                for i, (example, expected_answer, prompt, output) in enumerate(
                        zip(batch_data, expected_answers, prompts, outputs)):
                    try:
                        # Decode and extract answer — take only the first line so that
                        # trailing continuations (e.g. "\n\nQ: ...") are ignored
                        generated_text = self.tokenizer.decode(output, skip_special_tokens=True)
                        answer_part = generated_text[len(prompt):].split('\n')[0].strip()

                        # Clean up the answer
                        answer_part = self._clean_generated_answer(answer_part)

                        # Strict evaluation
                        is_correct = self._strict_check_answer_correct(expected_answer, answer_part)

                        if is_correct:
                            correct += 1
                        else:
                            # Classify wrong answer: format (not QA-style) vs semantic (wrong entity)
                            error_type = self._classify_wrong_answer(expected_answer, answer_part)
                            if error_type == "format":
                                wrong_format += 1
                            else:
                                wrong_semantic += 1
                        total += 1

                        # Track per-class accuracy and wrong-answer types
                        example_class = example.get(category_column, 'UNK')
                        if example_class not in class_correct:
                            class_correct[example_class] = 0
                            class_total[example_class] = 0
                            class_wrong_format[example_class] = 0
                            class_wrong_semantic[example_class] = 0
                        if is_correct:
                            class_correct[example_class] += 1
                        else:
                            if error_type == "format":
                                class_wrong_format[example_class] += 1
                            else:
                                class_wrong_semantic[example_class] += 1
                        class_total[example_class] += 1

                        # Print first few examples
                        example_idx = batch_start + i
                        if example_idx < 3:
                            print(f"\n📝 Example {example_idx + 1}:")
                            print(f"   Question: {questions[i]}")
                            print(f"   Expected: '{expected_answer}'")
                            print(f"   Generated: '{answer_part}'")
                            print(f"   Correct: {is_correct}")

                    except Exception as e:
                        print(f"\n❌ Error processing example {batch_start + i}: {e}")
                        total += 1
                        continue

                # Update progress bar (less frequently)
                if batch_start % (batch_size * 5) == 0:  # Update every 5 batches
                    current_accuracy = correct / total if total > 0 else 0.0
                    pbar.set_postfix({
                        'Acc': f'{current_accuracy:.3f}',
                        'Correct': f'{correct}/{total}',
                        'Batch': f'{batch_start // batch_size + 1}/{(len(test_data) + batch_size - 1) // batch_size}'
                    })
                pbar.update(len(batch_data))

            except Exception as e:
                print(f"\n❌ Error processing batch {batch_start // batch_size + 1}: {e}")
                # Mark all examples in this batch as incorrect
                total += len(batch_data)
                pbar.update(len(batch_data))
                continue

        # Close progress bar
        pbar.close()

        # Calculate final statistics
        accuracy = correct / total if total > 0 else 0.0
        eval_time = time.time() - eval_start_time

        # Calculate per-class accuracies
        class_accuracies = {}
        for class_name in class_total:
            class_accuracies[class_name] = class_correct[class_name] / class_total[class_name] if class_total[
                                                                                                      class_name] > 0 else 0.0

        print(f"\n📊 Evaluation Results:")
        print(f"   ✅ Overall Accuracy: {accuracy:.3f} ({correct}/{total})")
        wrong_total = wrong_format + wrong_semantic
        if wrong_total > 0:
            print(
                f"   ❌ Wrong answers: {wrong_total} total — format: {wrong_format} (not QA-style, e.g. too long/multi-line), semantic: {wrong_semantic} (wrong entity)")
        print(f"   ⏱️  Time: {eval_time:.1f}s")
        print(f"   ⚡ Speed: {len(test_data) / eval_time:.1f} examples/sec")
        print(f"   📦 Batch size: {batch_size}")

        # Print per-class accuracies
        if class_accuracies:
            print(f"   📊 Per-class accuracies:")
            for class_name, class_acc in sorted(class_accuracies.items()):
                line = f"      {class_name}: {class_acc:.3f} ({class_correct[class_name]}/{class_total[class_name]})"
                wf = class_wrong_format.get(class_name, 0)
                ws = class_wrong_semantic.get(class_name, 0)
                if wf + ws > 0:
                    line += f" [wrong: format={wf}, semantic={ws}]"
                print(line)

        # Store per-class accuracies and wrong-answer breakdown for callers
        self._last_eval_class_accuracies = class_accuracies
        self._last_eval_wrong_format_count = wrong_format
        self._last_eval_wrong_semantic_count = wrong_semantic
        self._last_eval_wrong_format_by_class = dict(class_wrong_format)
        self._last_eval_wrong_semantic_by_class = dict(class_wrong_semantic)

        if self.use_wandb and wrong_total > 0:
            try:
                wandb.log({
                    "eval/wrong_format_count": wrong_format,
                    "eval/wrong_semantic_count": wrong_semantic,
                    "eval/wrong_format_ratio": wrong_format / wrong_total,
                    "eval/wrong_semantic_ratio": wrong_semantic / wrong_total,
                })
            except Exception:
                pass

        return accuracy

    def _clean_generated_answer(self, answer: str) -> str:
        """Clean up generated answer"""
        prefixes_to_remove = [
            "The answer is", "Answer:", "A:", "The answer:",
            "Based on the information", "According to", "I believe",
            "A single-select", "The correct answer is"
        ]

        cleaned = answer.strip()
        for prefix in prefixes_to_remove:
            if cleaned.lower().startswith(prefix.lower()):
                cleaned = cleaned[len(prefix):].strip()

        import re
        cleaned = re.sub(r'^\s*[:\-]\s*', '', cleaned)
        cleaned = cleaned.strip()

        return cleaned

    def _strict_check_answer_correct(self, expected: str, generated: str) -> bool:
        """Evaluate correctness with a tiered match strategy:

          1) exact (case-insensitive) — always first
          2) punctuation-normalized exact (strips .,;:!?'"-/_, collapses whitespace)
             — catches "F.C." ↔ "FC", "U.S.A." ↔ "USA", "Paris, France" ↔ "Paris France"
          3) [exact-mode short-circuit] when eval_exact_match=True, stop here
          4) word-boundary substring — "English" inside "17th century English"
          5) fuzzy ratio (difflib.SequenceMatcher) ≥ --eval_fuzzy_threshold
             — catches paraphrases with same content, e.g. "Paris Saint-Germain FC"
             ↔ "Paris Saint-Germain F.C." (ratio ≈ 0.96)

        --eval_fuzzy_threshold = 0 disables tier 5. eval_exact_match=True disables tiers 4-5.
        """
        import re
        expected = expected.strip().lower()
        generated = generated.strip().lower()

        # Tier 1: exact
        if expected == generated:
            return True

        # Tier 2: punctuation-normalized exact
        def _norm(s: str) -> str:
            # Strip common punctuation and collapse whitespace.
            return re.sub(r'\s+', ' ', re.sub(r"[.,;:!?'\"\-/_]", '', s)).strip()

        n_exp, n_gen = _norm(expected), _norm(generated)
        if n_exp and n_exp == n_gen:
            return True

        # Exact-mode short-circuit
        if getattr(self, 'eval_exact_match', False):
            return False

        # Tier 4: word-boundary substring
        pattern = r'(?<![a-z])' + re.escape(expected) + r'(?![a-z])'
        if re.search(pattern, generated):
            return True

        # Tier 5: fuzzy ratio. Skip when threshold <= 0 (disabled) or strings too short to be meaningful.
        fuzzy_thr = float(getattr(self, 'eval_fuzzy_threshold', 0.95) or 0.0)
        if fuzzy_thr > 0 and n_exp and n_gen and min(len(n_exp), len(n_gen)) >= 3:
            from difflib import SequenceMatcher
            ratio = SequenceMatcher(None, n_exp, n_gen).ratio()
            if ratio >= fuzzy_thr:
                return True

        return False

    def _classify_wrong_answer(
            self,
            expected: str,
            generated: str,
            *,
            max_answer_chars: int = 150,
            max_answer_words: int = 25,
    ) -> Literal["format", "semantic"]:
        """
        Classify a wrong answer as format error (not in QA format) or semantic error (wrong entity).
        Format: empty, too long, multi-line, or otherwise not a short single-answer format.
        Semantic: answer is in acceptable format but wrong entity/content.
        """
        gen = (generated or "").strip()
        # Empty or whitespace-only -> format
        if not gen:
            return "format"
        # Multi-line (model continued with extra lines) -> format
        if "\n" in gen:
            return "format"
        # Too long (rambling, not short QA style) -> format
        if len(gen) > max_answer_chars:
            return "format"
        words = gen.split()
        if len(words) > max_answer_words:
            return "format"
        # Otherwise wrong content -> semantic (different entity)
        return "semantic"
