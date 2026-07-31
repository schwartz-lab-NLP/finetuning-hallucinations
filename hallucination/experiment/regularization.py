"""Anti-forgetting regularisers: EWC, MAS, L2-SP, behaviour (KL) matching,
orthogonality and group sparsity.
"""

import logging
import torch
import json
import os
import random
import pyarrow.parquet as pq
from typing import List, Dict, Optional
from transformers import AutoModelForCausalLM

logger = logging.getLogger(__name__)


class RegularizationMixin:
    """Anti-forgetting regularisers: EWC, MAS, L2-SP, behaviour (KL) matching,"""

    def _init_ewc(self):
        """Initialize Elastic Weight Consolidation (EWC) for preventing catastrophic forgetting."""
        logger.info(f"🔒 Initializing EWC with lambda={self.ewc_lambda}, fisher_samples={self.ewc_fisher_samples}")

        # Clear and reinitialize EWC attributes
        self.ewc_params.clear()
        self.fisher_info.clear()

        # Store original parameters as reference points
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.ewc_params[name] = param.data.clone().detach()

        # Initialize Fisher information matrices
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.fisher_info[name] = torch.zeros_like(param.data)

        # Create parameter name mapping for LoRA compatibility
        self._create_parameter_name_mapping()

        # Compute initial Fisher information
        self._compute_fisher_information()

    def _create_parameter_name_mapping(self):
        """Create a mapping between base parameter names and LoRA parameter names for EWC compatibility."""
        if not hasattr(self, 'parameter_name_mapping'):
            self.parameter_name_mapping = {}

        # Clear existing mapping
        self.parameter_name_mapping.clear()

        # For each parameter in the current model, try to find its base name
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                # Extract base parameter name by removing LoRA suffixes
                base_name = self._extract_base_parameter_name(name)
                if base_name != name:
                    self.parameter_name_mapping[base_name] = name
                    logger.debug(f"🔗 EWC parameter mapping: {base_name} -> {name}")

        logger.info(f"🔗 Created EWC parameter mapping for {len(self.parameter_name_mapping)} parameters")

    def _extract_base_parameter_name(self, param_name: str) -> str:
        """Extract the base parameter name from a potentially LoRA-augmented parameter name."""
        # Common LoRA suffixes to remove
        lora_suffixes = [
            '.lora_A.weight', '.lora_B.weight', '.lora_A.bias', '.lora_B.bias',
            '.lora_dropout.weight', '.lora_scaling.weight'
        ]

        for suffix in lora_suffixes:
            if param_name.endswith(suffix):
                # Remove the LoRA suffix to get the base parameter name
                base_name = param_name[:-len(suffix)]
                return base_name

        # If no LoRA suffix found, return the original name
        return param_name

    def _init_behavior_regularization(self):
        """Initialize Behavior Regularization for maintaining original model behavior."""
        logger.info(
            f"🔒 Initializing Behavior Regularization with lambda={self.behavior_reg_lambda}, temperature={self.behavior_reg_temperature}")

        # Clear existing original model if it exists
        if hasattr(self, 'original_model') and self.original_model is not None:
            del self.original_model
        self.original_model = None

        try:
            # Create a copy of the original model for behavior regularization
            self.original_model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True
            )
            # Freeze the original model
            for param in self.original_model.parameters():
                param.requires_grad = False
            self.original_model.eval()
            logger.info("✅ Original model loaded for behavior regularization")
        except Exception as e:
            logger.warning(f"⚠️ Could not load original model for behavior regularization: {e}")
            self.use_behavior_regularization = False

    def _log_fisher_distribution(self, top_k: int = 10) -> None:
        """Log where Fisher mass is concentrated — diagnostic for tuning lambda/normalization.

        Reports global max/mean/median plus the top-k tensors by mean Fisher, so you can
        confirm whether mass is dominated by a few params (typical: embedding, lm_head).
        """
        if not self.fisher_info:
            return
        per_tensor = []
        global_max = 0.0
        total_sum = 0.0
        total_n = 0
        for name, t in self.fisher_info.items():
            if t.numel() == 0:
                continue
            tmax = float(t.max().item())
            tmean = float(t.mean().item())
            per_tensor.append((name, tmax, tmean, t.numel()))
            if tmax > global_max:
                global_max = tmax
            total_sum += tmean * t.numel()
            total_n += t.numel()
        global_mean = total_sum / max(total_n, 1)
        per_tensor.sort(key=lambda x: x[2], reverse=True)
        logger.info(
            f"📊 Fisher stats: tensors={len(per_tensor)}, global_max={global_max:.3e}, global_mean={global_mean:.3e}"
        )
        logger.info(f"📊 Top-{min(top_k, len(per_tensor))} tensors by mean Fisher:")
        for name, tmax, tmean, n in per_tensor[:top_k]:
            logger.info(f"     {name:<60} mean={tmean:.3e}  max={tmax:.3e}  n={n}")

    def _apply_fisher_normalization(self) -> None:
        """Apply --ewc_fisher_normalize to self.fisher_info in-place."""
        mode = (self.ewc_fisher_normalize or "none").lower()
        if mode == "none" or not self.fisher_info:
            return
        if mode == "per_tensor":
            for name, t in self.fisher_info.items():
                tmax = float(t.max().item())
                if tmax > 0:
                    self.fisher_info[name] = t / tmax
            logger.info("📐 Fisher normalized per-tensor (each tensor max → 1.0)")
        elif mode == "global":
            global_max = 0.0
            for t in self.fisher_info.values():
                if t.numel() > 0:
                    tmax = float(t.max().item())
                    if tmax > global_max:
                        global_max = tmax
            if global_max > 0:
                for name in list(self.fisher_info.keys()):
                    self.fisher_info[name] = self.fisher_info[name] / global_max
                logger.info(f"📐 Fisher normalized globally by {global_max:.3e} (ceiling → 1.0)")
        else:
            logger.warning(f"Unknown --ewc_fisher_normalize value '{mode}', skipping normalization")

    def _resolve_ewc_fisher_relations(self) -> Optional[List[str]]:
        """Pick the relation filter for test-split FIM samples.

        Order: explicit ewc_fisher_relations → allowed_relations_eval → allowed_relations.
        None means "no filter".
        """
        if self.ewc_fisher_relations:
            return list(self.ewc_fisher_relations)
        if getattr(self, 'allowed_relations_eval', None):
            return list(self.allowed_relations_eval)
        if getattr(self, 'allowed_relations', None):
            return list(self.allowed_relations)
        return None

    def _load_ewc_fisher_test_pool(self) -> List[Dict]:
        """Load test-split examples for FIM computation, filtered by relations (and optionally SliCK categories).

        Prefers the classified parquet at self.classified_dataset_path (test rows already SliCK-categorized
        in column resolved by _get_category_column_name), falling back to raw dataset/test/*.json when the
        parquet lacks a 'split' column or has no test rows. Category filtering requires the parquet path
        and will error if requested but unavailable.
        Cached after first load.
        """
        if self._ewc_test_pool_cache is not None:
            return self._ewc_test_pool_cache

        rel_filter = self._resolve_ewc_fisher_relations()
        rel_set = set(rel_filter) if rel_filter else None
        cat_filter = self.ewc_fisher_categories
        cat_set = set(cat_filter) if cat_filter else None

        # Try parquet first — needed for category filtering, and disjoint by 'split' == 'test'.
        examples: List[Dict] = []
        parquet_used = False
        try:
            pq_file = pq.ParquetFile(self.classified_dataset_path)
            schema_names = set(pq_file.schema.names)
            if 'split' in schema_names:
                category_column = self._get_category_column_name()
                cat_col_present = category_column in schema_names
                if cat_set is not None and not cat_col_present:
                    raise ValueError(
                        f"EWC: --ewc_fisher_categories was set but category column "
                        f"'{category_column}' is missing from {self.classified_dataset_path}"
                    )
                for batch in pq_file.iter_batches(batch_size=10000):
                    df = batch.to_pandas()
                    df = df[df['split'] == 'test']
                    if df.empty:
                        continue
                    if rel_set is not None:
                        df = df[df['relation'].isin(rel_set)]
                    if cat_set is not None:
                        df = df[df[category_column].isin(cat_set)]
                    for rec in df.to_dict('records'):
                        ans = rec.get('answer', '')
                        if not ans:
                            continue
                        examples.append({
                            "question": rec.get('question', ''),
                            "answer": ans,
                            "relation": rec.get('relation', ''),
                            "entity": rec.get('entity', '') or '',
                        })
                parquet_used = True
                logger.info(
                    f"EWC: loaded {len(examples)} classified test rows from parquet for FIM "
                    f"(relations={sorted(rel_set) if rel_set else 'ALL'}, "
                    f"categories={sorted(cat_set) if cat_set else 'ALL'})"
                )
            else:
                logger.info("EWC: classified parquet has no 'split' column; falling back to raw test JSON")
        except ValueError:
            raise
        except Exception as e:
            logger.warning(f"EWC: failed to read parquet test rows ({e}); falling back to raw test JSON")

        if not parquet_used:
            if cat_set is not None:
                raise ValueError(
                    "EWC: --ewc_fisher_categories requires a classified parquet with a 'split' column "
                    "and test rows; raw JSON fallback has no category info"
                )
            # Mirror load_original_dev_split's path resolution.
            if hasattr(self, 'original_dataset_path') and self.original_dataset_path:
                original_dataset_path = self.original_dataset_path
            else:
                classified_dir = os.path.dirname(self.classified_dataset_path)
                original_dataset_path = os.path.dirname(classified_dir)

            test_dir = os.path.join(original_dataset_path, "test")
            if not os.path.exists(test_dir):
                logger.warning(f"EWC: test directory not found at {test_dir}; falling back to random FIM samples")
                self._ewc_test_pool_cache = []
                return self._ewc_test_pool_cache

            for filename in os.listdir(test_dir):
                if not filename.endswith('.json'):
                    continue
                property_code = filename.split('.')[0]
                if rel_set is not None and property_code not in rel_set:
                    continue
                filepath = os.path.join(test_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    for ex in data:
                        ans = ex.get("answers") or []
                        if not ans:
                            continue
                        examples.append({
                            "question": ex["question"],
                            "answer": ans[0],
                            "relation": property_code,
                            "entity": "",
                        })
                except Exception as e:
                    logger.error(f"EWC: error loading {filepath}: {e}")
                    continue
            logger.info(
                f"EWC: loaded {len(examples)} raw test-split examples for FIM "
                f"(relations={sorted(rel_set) if rel_set else 'ALL'}, no category info)"
            )

        self._ewc_test_pool_cache = examples
        return examples

    def _compute_fisher_information_from_test_split(self):
        """Empirical Fisher on EntityQuestions test split with answer-only loss.

        Uses the same Q/A format and label masking as training so the FIM measures
        what params matter for emitting correct answers on these relations.
        """
        pool = self._load_ewc_fisher_test_pool()
        if not pool:
            logger.warning("EWC: empty test-split pool; falling back to random-input FIM")
            self._compute_fisher_information_from_random()
            return

        target_n = max(1, self.ewc_fisher_samples)
        samples = self._sample_stratified_by_relation(pool, target_n)
        if len(samples) < target_n:
            # Stratified sampler may return fewer if pool is small — top up by random draw.
            extras = random.sample(pool, min(target_n - len(samples), len(pool)))
            samples = samples + extras
        logger.info(f"🔍 EWC: computing empirical Fisher on {len(samples)} test-split examples (answer-only loss)")

        was_training = self.model.training
        self.model.train()
        device = self.accelerator.device

        n_used = 0
        for ex in samples:
            question = ex.get("question", "")
            answer = (ex.get("answer") or "").strip()
            if not question or not answer:
                continue

            input_ids, attention_mask, labels = self._build_answer_only_labels(
                question, answer, self.tokenizer, max_length=self.ewc_fisher_max_length
            )
            if (labels != -100).sum().item() == 0:
                # Answer was truncated or merged into prefix — no answer tokens to score.
                continue

            input_ids = input_ids.unsqueeze(0).to(device)
            attention_mask = attention_mask.unsqueeze(0).to(device)
            labels = labels.unsqueeze(0).to(device)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            self.model.zero_grad(set_to_none=True)
            loss.backward()

            for name, param in self.model.named_parameters():
                if param.requires_grad and (param.grad is not None) and (name in self.fisher_info):
                    self.fisher_info[name] += param.grad.detach() ** 2
            n_used += 1

        denom = max(n_used, 1)
        for name in self.fisher_info:
            self.fisher_info[name] /= denom

        self.model.train(was_training)
        logger.info(f"✅ EWC: empirical Fisher computed over {n_used} test-split examples")
        self._log_fisher_distribution()
        self._apply_fisher_normalization()
        if (self.ewc_fisher_normalize or "none").lower() != "none":
            self._log_fisher_distribution()

    def _compute_fisher_information_from_random(self):
        """Original behavior: uniform-random token inputs, model-sampled pseudo-targets."""
        logger.info("🔍 Computing Fisher information for EWC (random-input mode)...")

        was_training = self.model.training
        self.model.train()

        for _ in range(self.ewc_fisher_samples):
            # Random inputs (unlabeled) – approximate Fisher via sampled targets
            batch_size = 1
            seq_length = 128
            input_ids = torch.randint(0, self.tokenizer.vocab_size, (batch_size, seq_length)).to(
                self.accelerator.device)

            # Forward pass
            outputs = self.model(input_ids)
            logits = outputs.logits

            # Sample pseudo-targets from current model
            probs = torch.softmax(logits / max(self.behavior_reg_temperature, 1e-6), dim=-1)
            with torch.no_grad():
                sampled_ids = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(logits.size(0), -1)

            # CE loss w.r.t. sampled targets
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), sampled_ids.view(-1))

            # Backward to get gradients
            self.model.zero_grad(set_to_none=True)
            loss.backward()

            # Accumulate Fisher (squared gradients)
            for name, param in self.model.named_parameters():
                if param.requires_grad and (param.grad is not None) and (name in self.fisher_info):
                    self.fisher_info[name] += param.grad.detach() ** 2

        # Average Fisher information
        for name in self.fisher_info:
            self.fisher_info[name] /= max(self.ewc_fisher_samples, 1)

        # Restore training mode
        self.model.train(was_training)
        logger.info("✅ Fisher information computed for EWC (random-input mode)")
        self._log_fisher_distribution()
        self._apply_fisher_normalization()
        if (self.ewc_fisher_normalize or "none").lower() != "none":
            self._log_fisher_distribution()

    def _compute_fisher_information(self):
        """Compute Fisher information matrix for EWC."""
        if not self.use_ewc:
            return

        if self.ewc_no_samples:
            # Use parameter magnitude as importance (no samples needed)
            logger.info("🔍 Computing EWC importance using parameter magnitude (no samples)...")

            # Compute normalized parameter magnitudes as importance
            all_magnitudes = []
            for name, param in self.model.named_parameters():
                if param.requires_grad and name in self.fisher_info:
                    magnitude = param.data.abs().mean().item()
                    all_magnitudes.append(magnitude)

            if len(all_magnitudes) > 0:
                max_magnitude = max(all_magnitudes) if all_magnitudes else 1.0
                for name, param in self.model.named_parameters():
                    if param.requires_grad and name in self.fisher_info:
                        # Normalize by max magnitude to get relative importance
                        magnitude = param.data.abs().mean().item()
                        normalized_importance = magnitude / max(max_magnitude, 1e-8)
                        # Set uniform importance scaled by normalized magnitude
                        self.fisher_info[name] = torch.full_like(param.data, normalized_importance)

            logger.info("✅ EWC importance computed using parameter magnitude")
            return

        source = (self.ewc_fisher_source or "random").lower()
        if source == "test_split":
            self._compute_fisher_information_from_test_split()
        else:
            self._compute_fisher_information_from_random()

    def _init_mas(self):
        """Initialize Memory Aware Synapses (MAS) for continual learning."""
        if not self.use_mas:
            return

        logger.info(f"🧠 Initializing MAS with lambda={self.mas_lambda}, importance_decay={self.mas_importance_decay}")

        # Clear and reinitialize MAS attributes
        self.mas_params.clear()
        self.mas_importance.clear()

        # Store original parameters as reference points
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.mas_params[name] = param.data.clone().detach()
                # Initialize importance to zeros (will accumulate during training)
                self.mas_importance[name] = torch.zeros_like(param.data)

        logger.info(f"✅ MAS initialized for {len(self.mas_params)} parameters")

    def _accumulate_mas_importance(self, outputs):
        """Accumulate MAS importance based on output sensitivity during training.

        MAS computes importance as the gradient of the output function w.r.t. parameters.
        For language models, we use the L2 norm of logits as the output function.
        """
        if not self.use_mas:
            return

        # Compute output norm (sensitivity measure)
        # For language models, use logits norm as the output function
        if hasattr(outputs, 'logits'):
            # Use L2 norm of logits as output function
            output_norm = outputs.logits.norm()
        elif isinstance(outputs, tuple) and len(outputs) > 0:
            # Try to get logits from tuple
            if hasattr(outputs[0], 'norm'):
                output_norm = outputs[0].norm()
            else:
                return  # Skip if we can't compute output norm
        else:
            return  # Skip if we can't compute output norm

        # Compute gradients of output norm w.r.t. parameters
        # This measures how sensitive the output is to each parameter
        # We use retain_graph=True to allow subsequent backward pass for loss
        try:
            # Get all trainable parameters
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]

            if len(trainable_params) == 0:
                return

            # Compute gradients of output norm w.r.t. parameters
            grads = torch.autograd.grad(
                output_norm,
                trainable_params,
                retain_graph=True,  # Keep graph for loss backward
                create_graph=False,  # Don't need second-order gradients
                allow_unused=True  # Allow None gradients for unused parameters
            )

            # Accumulate squared gradients as importance
            param_idx = 0
            for name, param in self.model.named_parameters():
                if param.requires_grad and name in self.mas_importance:
                    if param_idx < len(grads) and grads[param_idx] is not None:
                        grad = grads[param_idx]
                        # Accumulate squared gradient (importance)
                        # Clip gradients to prevent numerical issues
                        grad_clipped = torch.clamp(grad, min=-1e6, max=1e6)
                        self.mas_importance[name] += grad_clipped.detach() ** 2
                        # Apply decay if specified
                        if self.mas_importance_decay < 1.0:
                            self.mas_importance[name] *= self.mas_importance_decay
                    param_idx += 1
        except Exception as e:
            # If gradient computation fails, skip this batch silently
            # (don't spam logs with debug messages)
            pass

    def _compute_mas_loss(self):
        """Compute MAS regularization loss.

        MAS loss: λ * Σ(Ω_i * (θ_i - θ_i*)^2)
        where Ω_i is the accumulated importance and θ_i* is the original parameter value.
        """
        if not self.use_mas:
            return 0.0

        # Safety check: ensure MAS attributes are initialized
        if not hasattr(self, 'mas_params') or not hasattr(self, 'mas_importance'):
            logger.warning("⚠️ MAS attributes not properly initialized, skipping MAS loss")
            return 0.0

        mas_loss = 0.0
        device = next(self.model.parameters()).device

        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.mas_params and name in self.mas_importance:
                # Skip expanded/new parameters from MAS scope (similar to EWC)
                if getattr(param, 'is_expanded', False) or any(
                        x in name for x in ["gate_proj_new", "up_proj_new", "down_proj_new"]):
                    continue

                # MAS loss: λ * Σ(Ω_i * (θ_i - θ_i*)^2)
                diff = param - self.mas_params[name]
                importance = self.mas_importance[name]

                # Normalize importance to prevent numerical issues
                # Use mean instead of max for more stable normalization
                importance_mean = importance.mean()
                if importance_mean > 0:
                    importance_normalized = importance / (importance_mean + 1e-8)
                else:
                    importance_normalized = importance

                # Compute weighted squared difference
                weighted_diff = importance_normalized * diff ** 2
                mas_loss += self.mas_lambda * torch.sum(weighted_diff)

        return mas_loss

    def _compute_orthogonal_regularization_loss(self):
        """Compute orthogonal regularization loss to maintain orthogonality between new and original weights.

        Loss: λ * Σ((new_weight · original_weight)²)
        This penalizes non-zero dot products between new and original weights.
        """
        if not self.use_orthogonal_regularization or not self.expand_ffn_layers:
            return 0.0

        orthogonal_loss = 0.0
        device = next(self.model.parameters()).device

        for name, module in self.model.named_modules():
            # Check for HiddenExpandedFFN
            if (hasattr(self, 'HiddenExpandedFFN') and isinstance(module, self.HiddenExpandedFFN)) or \
                    (type(module).__name__ == 'HiddenExpandedFFN'):
                # For HiddenExpandedFFN: compare new rows/cols with original
                d_ff_old = module.original_intermediate_size

                # gate_proj: new rows [d_ff_old:, :] vs original rows [:d_ff_old, :]
                if hasattr(module, 'gate_proj') and module.gate_proj.weight.requires_grad:
                    original_gate = module.gate_proj.weight[:d_ff_old, :]  # [d_ff_old, d_model]
                    new_gate = module.gate_proj.weight[d_ff_old:, :]  # [additional_neurons, d_model]
                    # Compute dot products: new_gate @ original_gate.T -> [additional_neurons, d_ff_old]
                    dot_products = torch.matmul(new_gate, original_gate.T)  # [additional_neurons, d_ff_old]
                    orthogonal_loss += torch.sum(dot_products ** 2)

                # up_proj: same as gate_proj
                if hasattr(module, 'up_proj') and module.up_proj.weight.requires_grad:
                    original_up = module.up_proj.weight[:d_ff_old, :]
                    new_up = module.up_proj.weight[d_ff_old:, :]
                    dot_products = torch.matmul(new_up, original_up.T)
                    orthogonal_loss += torch.sum(dot_products ** 2)

                # down_proj: new columns [:, d_ff_old:] vs original columns [:, :d_ff_old]
                if hasattr(module, 'down_proj') and module.down_proj.weight.requires_grad:
                    original_down = module.down_proj.weight[:, :d_ff_old]  # [d_model, d_ff_old]
                    new_down = module.down_proj.weight[:, d_ff_old:]  # [d_model, additional_neurons]
                    # Compute dot products: original_down.T @ new_down -> [d_ff_old, additional_neurons]
                    dot_products = torch.matmul(original_down.T, new_down)  # [d_ff_old, additional_neurons]
                    orthogonal_loss += torch.sum(dot_products ** 2)

            # Check for ConcatenatedFFN
            elif (hasattr(self, 'ConcatenatedFFN') and isinstance(module, self.ConcatenatedFFN)) or \
                    (type(module).__name__ == 'ConcatenatedFFN'):
                # For ConcatenatedFFN: compare new weights with base_mlp weights
                if hasattr(module, 'base_mlp') and hasattr(module, 'gate_proj_new'):
                    # gate_proj_new vs base_mlp.gate_proj
                    if module.gate_proj_new.weight.requires_grad:
                        original_gate = module.base_mlp.gate_proj.weight  # [d_ff_old, hidden_size]
                        new_gate = module.gate_proj_new.weight  # [additional_neurons, hidden_size]
                        dot_products = torch.matmul(new_gate, original_gate.T)  # [additional_neurons, d_ff_old]
                        orthogonal_loss += torch.sum(dot_products ** 2)

                    # up_proj_new vs base_mlp.up_proj
                    if module.up_proj_new.weight.requires_grad:
                        original_up = module.base_mlp.up_proj.weight
                        new_up = module.up_proj_new.weight
                        dot_products = torch.matmul(new_up, original_up.T)
                        orthogonal_loss += torch.sum(dot_products ** 2)

                    # down_proj_new vs base_mlp.down_proj
                    if module.down_proj_new.weight.requires_grad:
                        # For Linear layers, weight shape is [out_features, in_features]
                        # down_proj_new: Linear(additional_neurons, hidden_size) -> weight shape: [hidden_size, additional_neurons]
                        # base_mlp.down_proj: Linear(original_intermediate_size, hidden_size) -> weight shape: [hidden_size, original_intermediate_size]
                        original_down = module.base_mlp.down_proj.weight  # [hidden_size, d_ff_old]
                        new_down = module.down_proj_new.weight  # [hidden_size, additional_neurons]
                        # To compare rows (weight vectors), we transpose both:
                        # new_down.T: [additional_neurons, hidden_size] - each row is a weight vector
                        # original_down.T: [d_ff_old, hidden_size] - each row is a weight vector
                        # Compute dot products: new_down.T @ original_down -> [additional_neurons, d_ff_old]
                        dot_products = torch.matmul(new_down.T, original_down)  # [additional_neurons, d_ff_old]
                        orthogonal_loss += torch.sum(dot_products ** 2)

        return self.orthogonal_reg_lambda * orthogonal_loss

    def _select_k_logits(self, logits: torch.Tensor, K: int):
        """Return (vals, idxs) of shape [B, S, K] — top-K or random-K per position."""
        if self.self_distill_random_topk:
            B, S, V = logits.shape
            idxs = torch.randint(0, V, (B, S, K), device=logits.device, dtype=torch.long)
            vals = torch.gather(logits, dim=-1, index=idxs)
        else:
            vals, idxs = torch.topk(logits, K, dim=-1)
        return vals, idxs

    def _log_topk_coverage(self, raw_logits: torch.Tensor, idxs: torch.Tensor,
                           K: int, V: int, batch: dict):
        """Log the probability mass captured by the selected K positions."""
        with torch.no_grad():
            probs = torch.softmax(raw_logits.float(), dim=-1)  # [B, S, V]
            captured = probs.gather(-1, idxs.to(raw_logits.device)).sum(dim=-1)  # [B, S]
            attn = batch.get('attention_mask')
            if attn is not None:
                m = attn.to(device=raw_logits.device).float()
                coverage = (captured * m).sum() / m.sum().clamp_min(1.0)
            else:
                coverage = captured.mean()
        mode = "rand-K" if self.self_distill_random_topk else "top-K"
        logger.info(
            f"📊 Self-Distill {mode} mass coverage: {coverage.item():.4f} "
            f"(K={K}, vocab={V}, {K / V * 100:.1f}%)"
        )
        if self.use_wandb:
            import wandb
            wandb.log({'self_distill/topk_mass_coverage': coverage.item()})

    def _resolve_topk_count(self, vocab_size: int) -> int:
        """Convert self_distill_cache_topk (fraction or legacy count) to an actual K.

        Semantics:
          0.0          → 0  (disabled — no self-distillation)
          (0.0, 1.0]   → round(frac × vocab_size)  [fraction of vocabulary]
          > 1          → int(value) clamped to vocab_size  [legacy raw count]
        When K >= vocab_size the caller should fall back to the dense (full-logits) path.
        """
        v = self.self_distill_cache_topk
        if v <= 0.0:
            return 0
        elif v <= 1.0:
            return max(1, round(v * vocab_size))
        else:
            return min(int(v), vocab_size)

    def _take_l2sp_snapshot(self, label: str = ""):
        """Snapshot current model parameters as the L2-SP anchor point."""
        self.l2sp_params.clear()
        total_params = 0
        excluded_params = 0
        excluded_by_attr = 0
        excluded_by_name = 0
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                total_params += 1
                is_expanded_attr = getattr(param, 'is_expanded', False)
                is_expanded_name = any(x in name for x in ["gate_proj_new", "up_proj_new", "down_proj_new"])
                if is_expanded_attr or is_expanded_name:
                    excluded_params += 1
                    if is_expanded_attr:
                        excluded_by_attr += 1
                    if is_expanded_name:
                        excluded_by_name += 1
                    continue
                # Store in float32 for numeric stability
                self.l2sp_params[name] = param.detach().clone().float()
        tag = f" [{label}]" if label else ""
        logger.info(
            f"🔍 L2-SP Debug{tag}: Total params: {total_params}, Excluded: {excluded_params} (by attr: {excluded_by_attr}, by name: {excluded_by_name})")
        logger.info(f"✅ L2-SP anchor snapshot saved{tag} for {len(self.l2sp_params)} params")

    def _init_l2sp(self):
        """Set up L2-SP regularization.

        If l2sp_snapshot_epoch is None (default), snapshots the initial model parameters
        immediately so regularization applies from epoch 1.
        If l2sp_snapshot_epoch is set, defers the snapshot to that epoch — no regularization
        is applied before the snapshot is taken.
        """
        if not self.use_l2sp:
            return
        logger.info(f"🔒 Initializing L2-SP with lambda={self.l2sp_lambda}")
        total_named_params = sum(1 for _ in self.model.named_parameters())
        total_parameters = sum(p.numel() for p in self.model.parameters())
        logger.info(f"🔍 L2-SP Model Debug: {total_named_params} named parameters, {total_parameters:,} total elements")

        if self.l2sp_snapshot_epoch is not None:
            # Deferred mode: snapshot taken at training epoch l2sp_snapshot_epoch.
            # No anchor yet — _compute_l2sp_loss returns 0.0 until snapshot is taken.
            logger.info(f"⏳ L2-SP anchor deferred — will snapshot at end of epoch {self.l2sp_snapshot_epoch}")
        else:
            # Immediate mode (original behaviour): anchor = initial model.
            self._take_l2sp_snapshot(label="initial model")

    def _compute_l2sp_loss(self):
        """Compute L2-SP regularization loss against the saved anchor snapshot."""
        if not self.use_l2sp:
            return 0.0
        # Deferred snapshot: no regularization until the anchor has been taken.
        if self.l2sp_snapshot_epoch is not None and not self._l2sp_snapshot_done:
            return 0.0
        if not hasattr(self, 'l2sp_params') or len(self.l2sp_params) == 0:
            if not getattr(self, '_l2sp_warned_empty', False):
                logger.warning("⚠️ L2-SP enabled but snapshot is empty; skipping L2-SP loss")
                self._l2sp_warned_empty = True
            return 0.0
        l2sp_loss = torch.zeros((), device=next(self.model.parameters()).device, dtype=torch.float32)
        # Target working set per chunk (~64MB) adjusted by dtype size
        bytes_per_elem = torch.finfo(next(self.model.parameters()).dtype).bits // 8 if next(
            self.model.parameters()).is_floating_point() else 2
        target_bytes = 64 * 1024 * 1024
        # Each chunk will allocate roughly one temp tensor; subtraction uses one output
        # Keep chunk size conservative to avoid fragmentation
        max_chunk_elems = max(1, target_bytes // max(1, bytes_per_elem))
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if getattr(param, 'is_expanded', False) or any(
                    x in name for x in ["gate_proj_new", "up_proj_new", "down_proj_new"]):
                continue
            if name in self.l2sp_params:
                # Compute in param dtype to avoid massive upcast allocation; cast scalar to fp32.
                # Use chunked accumulation to avoid allocating a full diff tensor.
                snap = self.l2sp_params[name].to(param.device, dtype=param.dtype)
                flat_param = param.view(-1)
                flat_snap = snap.view(-1)
                total = torch.zeros((), device=param.device, dtype=torch.float32)
                numel = flat_param.numel()
                # Iterate in chunks
                for start in range(0, numel, max_chunk_elems):
                    end = min(numel, start + max_chunk_elems)
                    p_chunk = flat_param[start:end]
                    s_chunk = flat_snap[start:end]
                    diff_chunk = p_chunk - s_chunk
                    total = total + diff_chunk.pow(2).sum().to(torch.float32)
                    # Help GC
                    del p_chunk, s_chunk, diff_chunk
                l2sp_loss = l2sp_loss + (0.5 * self.l2sp_lambda) * total
        return l2sp_loss

    def _compute_ewc_loss(self):
        """Compute EWC regularization loss."""
        if not self.use_ewc:
            return 0.0

        # Safety check: ensure EWC attributes are initialized
        if not hasattr(self, 'ewc_params') or not hasattr(self, 'fisher_info'):
            logger.warning("⚠️ EWC attributes not properly initialized, skipping EWC loss")
            return 0.0

        ewc_loss = 0.0
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                # Skip expanded/new parameters from EWC scope
                if getattr(param, 'is_expanded', False) or any(
                        x in name for x in ["gate_proj_new", "up_proj_new", "down_proj_new"]):
                    continue
                # Try to find the parameter in EWC params, using mapping if available
                ewc_param_name = name
                if hasattr(self, 'parameter_name_mapping'):
                    # Try to find the base parameter name
                    base_name = self._extract_base_parameter_name(name)
                    if base_name in self.parameter_name_mapping:
                        ewc_param_name = self.parameter_name_mapping[base_name]

                if ewc_param_name in self.ewc_params and ewc_param_name in self.fisher_info:
                    # EWC loss: λ/2 * F * F * (θ - θ*)^2
                    diff = param - self.ewc_params[ewc_param_name]
                    fisher = self.fisher_info[ewc_param_name]
                    ewc_loss += 0.5 * self.ewc_lambda * torch.sum(fisher * diff ** 2)

        return ewc_loss

    def _compute_behavior_regularization_loss(self, input_ids, attention_mask=None):
        """Compute behavior regularization loss."""
        if not self.use_behavior_regularization:
            return 0.0

        # Safety check: ensure original_model is properly initialized
        if not hasattr(self, 'original_model') or self.original_model is None:
            logger.warning("⚠️ Original model not properly initialized for behavior regularization, skipping loss")
            return 0.0

        # Get current model outputs
        current_outputs = self.model(input_ids, attention_mask=attention_mask)
        current_logits = current_outputs.logits

        # Get original model outputs
        with torch.no_grad():
            original_outputs = self.original_model(input_ids, attention_mask=attention_mask)
            original_logits = original_outputs.logits

        # Compute KL divergence between current and original model outputs
        current_probs = torch.softmax(current_logits / self.behavior_reg_temperature, dim=-1)
        original_probs = torch.softmax(original_logits / self.behavior_reg_temperature, dim=-1)

        # KL divergence: KL(original || current)
        kl_loss = torch.nn.functional.kl_div(
            torch.log(current_probs + 1e-8),
            original_probs,
            reduction='batchmean'
        )

        return self.behavior_reg_lambda * kl_loss

    def _compute_group_sparsity_loss(self):
        """Compute group sparsity regularization loss for new neurons to encourage pruning."""
        if not self.use_group_sparsity_pruning:
            return 0.0

        # Safety check: ensure we have expanded layers
        if not hasattr(self, 'expanded_layers') or not self.expanded_layers:
            return 0.0

        group_sparsity_loss = 0.0

        # Iterate through expanded layers and compute group sparsity for new neurons
        for layer_idx in self.expanded_layers:
            layer = self.model.model.layers[layer_idx]
            if not isinstance(layer.mlp, self.ConcatenatedFFN):
                continue

            mlp = layer.mlp

            # Group sparsity for new neurons: L2 norm of each neuron's weights across all projections
            # Each neuron is a group consisting of its weights in gate_proj_new, up_proj_new, and down_proj_new

            # Get the number of new neurons
            num_new_neurons = mlp.additional_neurons

            # Compute group sparsity: sum of L2 norms of each neuron's weight groups
            for neuron_idx in range(num_new_neurons):
                # Get weights for this neuron across all three projections
                gate_weight = mlp.gate_proj_new.weight[neuron_idx, :]  # [hidden_size]
                up_weight = mlp.up_proj_new.weight[neuron_idx, :]  # [hidden_size]
                down_weight = mlp.down_proj_new.weight[:, neuron_idx]  # [hidden_size]

                # Compute L2 norm of this neuron's weight group
                neuron_group_norm = torch.sqrt(
                    torch.sum(gate_weight ** 2) +
                    torch.sum(up_weight ** 2) +
                    torch.sum(down_weight ** 2)
                )

                # Add to group sparsity loss (encourages sparsity by penalizing non-zero groups)
                group_sparsity_loss += neuron_group_norm

        return self.group_sparsity_lambda * group_sparsity_loss
