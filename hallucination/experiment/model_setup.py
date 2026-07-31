"""Base model / tokenizer loading and LoRA target-module selection.
"""

import logging
import torch
from typing import List, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
import wandb
from ..utils.memory import log_memory_usage

logger = logging.getLogger(__name__)


class ModelSetupMixin:
    """Base model / tokenizer loading and LoRA target-module selection."""

    def setup_model_and_tokenizer(self) -> None:
        """Setup model and tokenizer with optimizations"""
        logger.info(f"Setting up model and tokenizer: {self.model_name}")

        # Load tokenizer with optimizations
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            padding_side='left',  # Important for decoder-only models
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Configure model loading based on device
        model_kwargs = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True
        }

        # Add memory optimizations for full fine-tuning
        if not self.use_lora:
            model_kwargs.update({
                "torch_dtype": torch.float16,  # Use float16 for full fine-tuning to save memory
                "device_map": "auto" if self.device == "cuda" else None,  # Let device_map handle placement
                "attn_implementation": "flash_attention_2" if self.device == "cuda" else "eager"
                # Use flash attention for memory efficiency
            })

        if self.device == "cuda":
            # Load directly on GPU 0 to avoid Flash-Attn warning about CPU init
            # Accelerator will still wrap and manage the model afterwards
            model_kwargs.update({
                "torch_dtype": torch.bfloat16,
                "device_map": {"": 0},  # place all weights on visible GPU 0
                "attn_implementation": "flash_attention_2"
            })

            if self.accelerator.is_main_process:
                logger.info("Using CUDA with bfloat16 and Flash Attention 2")
        elif self.device == "mps":
            model_kwargs.update({
                "torch_dtype": torch.float16,
                "device_map": None
            })
            logger.info("Using MPS with float16")
        else:
            model_kwargs.update({
                "torch_dtype": torch.float32,
                "device_map": None
            })
            logger.info("Using CPU with float32")

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs
        )

        # Model is already on device when using device_map; only log memory
        if self.device == "cuda":
            logger.info(f"✅ Model on device: {next(self.model.parameters()).device}")
            # Log GPU memory usage
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_allocated() / 1e9
                gpu_total = torch.cuda.get_device_properties(0).total_memory / 1e9
                logger.info(f"🧠 GPU Memory after model load: {gpu_memory:.1f}GB / {gpu_total:.1f}GB")
                if self.use_wandb:
                    wandb.log({
                        "gpu/memory_allocated_gb": gpu_memory,
                        "gpu/memory_total_gb": gpu_total,
                        "gpu/memory_utilization": gpu_memory / gpu_total
                    })
        elif self.device == "mps":
            self.model = self.model.to("mps")
            logger.info("✅ Model moved to MPS")

        # Apply LoRA configuration with Accelerator support (if enabled)
        if self.use_lora:
            # Create custom target modules if flexible projection config is specified
            if self.projection_layers_config is not None:
                target_modules = self._create_flexible_lora_target_modules()
            elif self.ffn_layers_to_train is not None:
                target_modules = self._create_custom_lora_target_modules()
            else:
                target_modules = None
            if self.device == "cuda":
                # Use adaptive LoRA rank based on number of GPUs
                num_gpus = self.accelerator.num_processes
                if self.accelerator.is_main_process:
                    logger.info(f"🔧 Configuring LoRA for {num_gpus} GPUs")

                # FIXED: Use custom target modules if provided, otherwise use adaptive defaults
                if target_modules is not None:
                    # Use flexible projection config or custom target modules
                    if num_gpus >= 4:
                        lora_rank = 16
                        lora_alpha = 32
                    elif num_gpus >= 2:
                        lora_rank = 12
                        lora_alpha = 24
                    else:
                        lora_rank = 8
                        lora_alpha = 16
                    logger.info(f"🔧 Using flexible projection config or custom target modules: {target_modules}")
                elif self.lora_target_modules is not None:
                    # Use user-specified target modules
                    target_modules = self.lora_target_modules
                    if num_gpus >= 4:
                        lora_rank = 16
                        lora_alpha = 32
                    elif num_gpus >= 2:
                        lora_rank = 12
                        lora_alpha = 24
                    else:
                        lora_rank = 8
                        lora_alpha = 16
                    logger.info(f"🔧 Using custom LoRA target modules: {target_modules}")
                else:
                    # Use adaptive defaults based on GPU count
                    if num_gpus >= 4:
                        lora_rank = 16
                        lora_alpha = 32
                        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
                    elif num_gpus >= 2:
                        lora_rank = 12
                        lora_alpha = 24
                        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj"]
                    else:
                        lora_rank = 8
                        lora_alpha = 16
                        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]
            else:
                # Non-CUDA setup
                lora_rank = 8  # Conservative for non-CUDA
                lora_alpha = 16
                if target_modules is not None:
                    # Use flexible projection config or custom target modules
                    logger.info(f"🔧 Using flexible projection config or custom target modules: {target_modules}")
                elif self.lora_target_modules is not None:
                    target_modules = self.lora_target_modules
                    logger.info(f"🔧 Using custom LoRA target modules: {target_modules}")
                else:
                    target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]

            # Allow explicit override of rank/alpha from CLI; alpha defaults to 2×rank
            # to match the adaptive heuristic above.
            _user_rank = getattr(self, 'lora_rank', None)
            _user_alpha = getattr(self, 'lora_alpha', None)
            if _user_rank is not None and _user_rank > 0:
                lora_rank = int(_user_rank)
                lora_alpha = int(_user_alpha) if (_user_alpha is not None and _user_alpha > 0) else 2 * lora_rank
                if self.accelerator.is_main_process:
                    logger.info(
                        f"🔧 LoRA rank overridden by --lora_rank: r={lora_rank}, alpha={lora_alpha}"
                    )

            if self.accelerator.is_main_process:
                logger.info(
                    f"🔧 Using adaptive LoRA: rank={lora_rank}, alpha={lora_alpha}, modules={len(target_modules)}")
                logger.info(f"🔧 Target modules: {target_modules}")

            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.05,
                target_modules=target_modules,
                bias="none",
                inference_mode=False,
            )

            self.model = get_peft_model(self.model, lora_config)

            # Initialize mitigation strategies after LoRA is applied to ensure parameter name consistency
            if self.use_ewc:
                self._init_ewc()
            if self.use_mas:
                self._init_mas()
            if self.use_behavior_regularization:
                self._init_behavior_regularization()

            if self.accelerator.is_main_process:
                logger.info("✅ LoRA applied successfully")
                self.model.print_trainable_parameters()

                # Debug: Show actual trainable parameter names
                trainable_params = [name for name, param in self.model.named_parameters() if param.requires_grad]
                logger.info(f"🔍 Trainable parameter count: {len(trainable_params)}")
                logger.info(f"🔍 Sample trainable parameters: {trainable_params[:10]}")
                if len(trainable_params) > 10:
                    logger.info(f"🔍 ... and {len(trainable_params) - 10} more")

                # Log LoRA details to wandb
                if self.use_wandb:
                    wandb.log({
                        "lora/rank": lora_rank,
                        "lora/alpha": lora_alpha,
                        "lora/dropout": 0.05,
                        "lora/target_modules": target_modules,
                        "lora/num_target_modules": len(target_modules),
                        "lora/ffn_layers_to_train": self.ffn_layers_to_train,
                        "lora/projection_layers_config": self.projection_layers_config,
                        "lora/trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                        "lora/total_parameters": sum(p.numel() for p in self.model.parameters()),
                        "lora/trainable_ratio": sum(
                            p.numel() for p in self.model.parameters() if p.requires_grad) / sum(
                            p.numel() for p in self.model.parameters())
                    })
        else:
            # Full fine-tuning path with optional freezing rules
            if self.accelerator.is_main_process:
                logger.info("Using full fine-tuning (no LoRA)")

            # First, set all parameters trainable
            for param in self.model.parameters():
                param.requires_grad = True

            # Optional: Expand FFN layers and train only new neurons + QKV (skip if expanding after self-distill snapshot)
            if getattr(self, 'expand_ffn_layers', False) and not getattr(self, 'expand_ffn_after_self_distill_snapshot',
                                                                         False):
                self._expand_ffn_layers_and_selective_training()

            # Apply trainable parameter groups if specified
            if self.trainable_parameter_groups is not None:
                logger.info(f"🔧 Applying trainable parameter groups: {self.trainable_parameter_groups}")
                groups = set(g.lower() for g in self.trainable_parameter_groups)
                # Freeze all first
                for _, param in self.model.named_parameters():
                    param.requires_grad = False

                # Apply group-based training
                for name, param in self.model.named_parameters():
                    lname = name.lower()
                    should_train = False

                    if "qkv" in groups and any(x in lname for x in ["q_proj", "k_proj", "v_proj"]):
                        should_train = True
                    elif "q_proj" in groups and "q_proj" in lname:
                        should_train = True
                    elif "k_proj" in groups and "k_proj" in lname:
                        should_train = True
                    elif "v_proj" in groups and "v_proj" in lname:
                        should_train = True
                    elif "gate_proj" in groups and "gate_proj" in lname:
                        should_train = True
                    elif "up_proj" in groups and "up_proj" in lname:
                        should_train = True
                    elif "down_proj" in groups and "down_proj" in lname:
                        should_train = True
                    elif "base_ffn" in groups and any(
                            x in lname for x in ["gate_proj", "up_proj", "down_proj"]) and "new" not in lname:
                        should_train = True
                    elif "new_ffn" in groups and any(
                            x in lname for x in ["gate_proj_new", "up_proj_new", "down_proj_new"]):
                        should_train = True
                    elif "lm_head" in groups and "lm_head" in lname:
                        should_train = True
                    elif "embeddings" in groups and any(x in lname for x in ["embed_tokens", "word_embeddings"]):
                        should_train = True
                    elif "attention_output" in groups and "o_proj" in lname:
                        should_train = True
                    elif "other" in groups:
                        should_train = True

                    if should_train:
                        param.requires_grad = True

            # Optional: freeze FFN (gate_proj, up_proj, down_proj) and o_proj
            if getattr(self, 'freeze_ffn_o_proj', False):
                frozen_param_count = 0
                total_param_count = 0
                for name, param in self.model.named_parameters():
                    total_param_count += param.numel()
                    lname = name.lower()
                    if any(x in lname for x in ["gate_proj", "up_proj", "down_proj", "o_proj"]):
                        param.requires_grad = False
                        frozen_param_count += param.numel()
                logger.info(f"Applied freeze_ffn_o_proj: froze {frozen_param_count:,} / {total_param_count:,} params")

            # Optional: train only q,k,v projections (freeze everything else except lm_head optionally)
            if getattr(self, 'train_only_qkv', False):
                trainable_param_count = 0
                total_param_count = 0
                for name, param in self.model.named_parameters():
                    total_param_count += param.numel()
                    lname = name.lower()
                    if ("q_proj" in lname) or ("k_proj" in lname) or ("v_proj" in lname):
                        param.requires_grad = True
                        trainable_param_count += param.numel()
                    elif ("lm_head" in lname) and getattr(self, 'keep_lm_head_trainable', True):
                        # keep output head trainable if requested
                        param.requires_grad = True
                        trainable_param_count += param.numel()
                    else:
                        param.requires_grad = False
                logger.info(
                    f"Applied train_only_qkv: trainable {trainable_param_count:,} / {total_param_count:,} params")

                # Enable gradient checkpointing to save memory
                if hasattr(self.model, 'gradient_checkpointing_enable'):
                    # Temporarily disable gradient checkpointing for expanded models to avoid gradient issues
                    if self.expand_ffn_layers:
                        logger.warning(
                            "⚠️  Disabling gradient checkpointing for FFN expanded models to avoid gradient computation issues")
                    else:
                        self.model.gradient_checkpointing_enable()
                        logger.info("Gradient checkpointing enabled for memory efficiency")

            # Initialize mitigation strategies for non-LoRA path
            if self.use_ewc:
                self._init_ewc()
            if self.use_mas:
                self._init_mas()
            if self.use_behavior_regularization:
                self._init_behavior_regularization()

            # Sanity log - Use the same corrected parameter counting logic
            if self.accelerator.is_main_process:
                # Count parameters that will actually receive gradients (accounting for gradient masking)
                total_trainable = 0
                total_params = sum(p.numel() for p in self.model.parameters())

                # Count QKV parameters (always trainable)
                qkv_params = 0
                for name, param in self.model.named_parameters():
                    if any(x in name.lower() for x in ["q_proj", "k_proj", "v_proj"]) and param.requires_grad:
                        qkv_params += param.numel()

                # Count new FFN neurons (only the new neurons, not the entire expanded tensors)
                new_ffn_params = 0
                for name, param in self.model.named_parameters():
                    if any(x in name.lower() for x in
                           ["gate_proj_new", "up_proj_new", "down_proj_new"]) and param.requires_grad:
                        new_ffn_params += param.numel()

                # Count base FFN parameters (when expand_without_freezing=True)
                base_ffn_params = 0
                if self.expand_without_freezing:
                    for name, param in self.model.named_parameters():
                        if "base_mlp" in name.lower() and param.requires_grad:
                            base_ffn_params += param.numel()

                # Count other trainable parameters (non-QKV, non-FFN, non-base-FFN)
                other_trainable = 0
                for name, param in self.model.named_parameters():
                    if param.requires_grad and not any(x in name.lower() for x in
                                                       ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj",
                                                        "down_proj", "base_mlp"]):
                        other_trainable += param.numel()

                total_trainable = qkv_params + new_ffn_params + base_ffn_params + other_trainable
                # Stash early count; final count will be recomputed after last policy
                early_trainable_params = total_trainable
                logger.debug(
                    f"(early) trainable params after initial policy: {early_trainable_params:,} / {total_params:,}")
                # (Final validation and print happen after all overrides)

            # Log memory after model setup
            log_memory_usage("after model setup")

            # Final recompute and definitive print of trainable params
            base_total = sum(p.numel() for _, p in self.model.named_parameters())
            if (self.ffn_expansion_mode == "hidden") and (not self.expand_without_freezing) and (
                    self.trainable_parameter_groups is None):
                # Report effective masked count instead of raw requires_grad for hidden selective mode
                effective_trainable = 0
                # QKV
                qkv_params_opt = 0
                for name, param in self.model.named_parameters():
                    if any(x in name.lower() for x in ["q_proj", "k_proj", "v_proj"]) and param.requires_grad:
                        qkv_params_opt += param.numel()
                effective_trainable += qkv_params_opt
                # New FFN slices
                new_ffn_params_opt = 0
                for mod in self.model.modules():
                    if (hasattr(self, 'HiddenExpandedFFN') and isinstance(mod, self.HiddenExpandedFFN)) or (
                            type(mod).__name__ == 'HiddenExpandedFFN'):
                        d_ff_old = getattr(mod, 'original_intermediate_size', None)
                        if d_ff_old is None:
                            continue
                        if hasattr(mod, 'gate_proj') and mod.gate_proj.weight.requires_grad:
                            new_ffn_params_opt += mod.gate_proj.weight[d_ff_old:].numel()
                            if mod.gate_proj.bias is not None and mod.gate_proj.bias.requires_grad:
                                new_ffn_params_opt += mod.gate_proj.bias[d_ff_old:].numel()
                        if hasattr(mod, 'up_proj') and mod.up_proj.weight.requires_grad:
                            new_ffn_params_opt += mod.up_proj.weight[d_ff_old:].numel()
                            if mod.up_proj.bias is not None and mod.up_proj.bias.requires_grad:
                                new_ffn_params_opt += mod.up_proj.bias[d_ff_old:].numel()
                        if hasattr(mod, 'down_proj') and mod.down_proj.weight.requires_grad:
                            new_ffn_params_opt += mod.down_proj.weight[:, d_ff_old:].numel()
                effective_trainable += new_ffn_params_opt
                # Other
                other_trainable_opt = 0
                for name, param in self.model.named_parameters():
                    if param.requires_grad and not any(x in name.lower() for x in
                                                       ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj",
                                                        "down_proj", "base_mlp", "gate_proj_new", "up_proj_new",
                                                        "down_proj_new", "embed_tokens", "word_embeddings", "lm_head"]):
                        other_trainable_opt += param.numel()
                effective_trainable += other_trainable_opt
                logger.info(f"Final trainable parameters (effective masked): {effective_trainable:,} / {base_total:,}")
                print(f"Trainable parameters: {effective_trainable:,}")
            else:
                final_trainable = sum(p.numel() for _, p in self.model.named_parameters() if p.requires_grad)
                logger.info(f"Final trainable parameters (post-policy): {final_trainable:,} / {base_total:,}")
                print(f"Trainable parameters: {final_trainable:,}")

            # Final guarantee: if expand_without_freezing is set and no explicit groups were provided,
            # ensure all parameters are trainable (pure non-freezing baseline)
            if self.expand_without_freezing and (self.trainable_parameter_groups is None):
                for _, param in self.model.named_parameters():
                    param.requires_grad = True

            # Post-policy validation of base FFN training state
            try:
                # If all params are trainable, skip noisy base-FFN validation
                if final_trainable == base_total:
                    logger.info("✅ Validation: all parameters are trainable (full fine-tuning mode)")
                else:
                    # For hidden mode, check if FFN parameters are trainable
                    if self.ffn_expansion_mode == "hidden":
                        ffn_trainable = any(
                            any(x in n.lower() for x in ["gate_proj", "up_proj", "down_proj"]) and p.requires_grad
                            for n, p in self.model.named_parameters())
                        if self.expand_without_freezing and not ffn_trainable:
                            logger.error("❌ Validation: expand_without_freezing=True but FFN appears frozen")
                        elif not self.expand_without_freezing and ffn_trainable and (
                                self.trainable_parameter_groups is None):
                            # In hidden selective mode, FFN tensors have requires_grad=True for masking; don't flag
                            logger.info(
                                "Validation: hidden selective mode detected; FFN tensors require_grad used for masking")
                    else:
                        # For parallel mode, check base_mlp parameters
                        base_ffn_trainable = any(
                            "base_mlp" in n.lower() and p.requires_grad for n, p in self.model.named_parameters())
                        if self.expand_without_freezing and not base_ffn_trainable:
                            logger.error("❌ Validation: expand_without_freezing=True but base FFN appears frozen")
                        elif not self.expand_without_freezing and base_ffn_trainable:
                            logger.error("❌ Validation: expand_without_freezing=False but base FFN appears trainable")
            except Exception as _val_err:
                logger.debug(f"Validation skipped due to: {_val_err}")

            # Ensure model is in training mode for gradient computation
            self.model.train()
            logger.info("✅ Model set to training mode for gradient computation")

            # Verify that some parameters actually require gradients
            sample_trainable_params = [p for p in self.model.parameters() if p.requires_grad][:5]
            if sample_trainable_params:
                logger.info(f"✅ Sample trainable parameters verified: {[p.shape for p in sample_trainable_params]}")
            else:
                logger.error("❌ No trainable parameters found!")
                raise ValueError("No trainable parameters found after setup")

            if final_trainable == 0:
                logger.error("❌ CRITICAL ERROR: No trainable parameters found!")
                logger.error("❌ This usually means:")
                logger.error("   1. All parameters were frozen")
                logger.error("   2. LoRA was not applied correctly")
                logger.error("   3. FFN expansion failed")

                # Debug: Show parameter status
                logger.error("🔍 Debugging parameter status:")
                for name, param in self.model.named_parameters():
                    if param.requires_grad:
                        logger.error(f"   ✅ {name}: {param.numel():,} params (trainable)")
                    else:
                        logger.error(f"   ❌ {name}: {param.numel():,} params (frozen)")
                        if param.numel() > 0:  # Only show first few frozen params
                            break

                raise ValueError(
                    "No trainable parameters found after applying freezing policy. Check the configuration.")

            # Initialize mitigation strategies after model is loaded
            # Note: EWC and Behavior Regularization will be initialized after LoRA is applied
            # to ensure parameter name consistency

            # Initialize L2-SP after all model setup is complete (including FFN expansion)
            if self.use_l2sp:
                self._init_l2sp()

    def _create_custom_lora_target_modules(self) -> List[str]:
        """Create custom LoRA target modules based on FFN layers specification"""
        if self.ffn_layers_to_train is None:
            return None

        # Always include QKV modules (all layers)
        target_modules = ["q_proj", "k_proj", "v_proj"]

        # Add FFN modules only for specified layers
        for layer_idx in self.ffn_layers_to_train:
            target_modules.extend([
                f"model.layers.{layer_idx}.mlp.gate_proj",
                f"model.layers.{layer_idx}.mlp.up_proj",
                f"model.layers.{layer_idx}.mlp.down_proj"
            ])

        logger.info(f"🔧 Created custom LoRA target modules:")
        logger.info(f"   QKV modules: all layers (q_proj, k_proj, v_proj)")
        logger.info(f"   FFN modules: layers {self.ffn_layers_to_train} (gate_proj, up_proj, down_proj)")
        logger.info(f"   Total target modules: {len(target_modules)}")

        return target_modules

    def _create_flexible_lora_target_modules(self) -> List[str]:
        """Create flexible LoRA target modules based on projection configuration"""
        if self.projection_layers_config is None:
            return None

        target_modules = []

        # Define available projection types and their module patterns
        projection_patterns = {
            'q_proj': 'q_proj',
            'k_proj': 'k_proj',
            'v_proj': 'v_proj',
            'o_proj': 'o_proj',
            'gate_proj': 'mlp.gate_proj',
            'up_proj': 'mlp.up_proj',
            'down_proj': 'mlp.down_proj'
        }

        # Process each projection type
        for projection_type, layers in self.projection_layers_config.items():
            if projection_type not in projection_patterns:
                logger.warning(f"Unknown projection type: {projection_type}")
                continue

            if layers is None or len(layers) == 0:
                # No layers specified means don't train this projection
                continue

            pattern = projection_patterns[projection_type]

            if layers == [-1]:  # Special case: all layers
                # Use simple pattern for all layers
                target_modules.append(pattern)
            else:
                # Use layer-specific patterns
                for layer_idx in layers:
                    if pattern.startswith('mlp.'):
                        # FFN modules need layer specification
                        target_modules.append(f"model.layers.{layer_idx}.{pattern}")
                    else:
                        # QKV and o_proj modules need layer specification
                        target_modules.append(f"model.layers.{layer_idx}.self_attn.{pattern}")

        logger.info(f"🔧 Created flexible LoRA target modules:")
        for projection_type, layers in self.projection_layers_config.items():
            if layers is None or len(layers) == 0:
                logger.info(f"   {projection_type}: not trained")
            elif layers == [-1]:
                logger.info(f"   {projection_type}: all layers")
            else:
                logger.info(f"   {projection_type}: layers {layers}")
        logger.info(f"   Total target modules: {len(target_modules)}")
        logger.info(f"   Target module names: {target_modules}")

        return target_modules

    def _create_original_params_model(self):
        """Create a copy of the model with only original parameters (dropping new FFN parameters)."""
        if not self.expand_ffn_layers:
            return None  # No expansion, so no need for original params model

        logger.info("🔍 Creating model with original parameters only for evaluation...")

        # Create a deep copy of the model
        import copy
        original_model = copy.deepcopy(self.model)

        # Replace ConcatenatedFFN modules with their base_mlp components
        for layer_idx, layer in enumerate(original_model.model.layers):
            if hasattr(layer.mlp, 'base_mlp'):
                # Replace the ConcatenatedFFN with just the base_mlp
                layer.mlp = layer.mlp.base_mlp
                logger.debug(f"Replaced ConcatenatedFFN in layer {layer_idx} with base_mlp")
            # Replace HiddenExpandedFFN with a compact base MLP cloned from top-left slices
            elif type(getattr(layer, 'mlp', None)).__name__ == 'HiddenExpandedFFN':
                widened = layer.mlp
                try:
                    import torch.nn as nn
                    d_model = widened.gate_proj.in_features
                    d_ff_old = getattr(widened, 'original_intermediate_size', None)
                    if d_ff_old is None:
                        continue
                    use_bias = widened.gate_proj.bias is not None
                    # Build a compact MLP with original sizes
                    compact = type('CompactFFN', (nn.Module,), {})()
                    compact.gate_proj = nn.Linear(d_model, d_ff_old, bias=use_bias)
                    compact.up_proj = nn.Linear(d_model, d_ff_old, bias=use_bias)
                    compact.down_proj = nn.Linear(d_ff_old, d_model, bias=use_bias)
                    # Copy weights/biases from top-left blocks
                    with torch.no_grad():
                        compact.gate_proj.weight.copy_(widened.gate_proj.weight[:d_ff_old])
                        compact.up_proj.weight.copy_(widened.up_proj.weight[:d_ff_old])
                        compact.down_proj.weight.copy_(widened.down_proj.weight[:, :d_ff_old])
                        if use_bias:
                            compact.gate_proj.bias.copy_(widened.gate_proj.bias[:d_ff_old])
                            compact.up_proj.bias.copy_(widened.up_proj.bias[:d_ff_old])
                            compact.down_proj.bias.copy_(widened.down_proj.bias)
                    # Attach act_fn and dropout if present
                    setattr(compact, 'act_fn', getattr(widened, 'act_fn', nn.SiLU()))
                    dropout = getattr(widened, 'dropout', nn.Identity())
                    setattr(compact, 'dropout',
                            dropout if isinstance(dropout, (nn.Dropout, nn.Identity)) else nn.Identity())

                    # Define forward
                    def _forward(self, x):
                        h = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
                        h = self.dropout(h)
                        return self.down_proj(h)

                    setattr(compact, 'forward', _forward.__get__(compact, compact.__class__))
                    layer.mlp = compact
                    logger.debug(f"Replaced HiddenExpandedFFN in layer {layer_idx} with compact base MLP from slices")
                except Exception as _e:
                    logger.warning(f"Failed to compact HiddenExpandedFFN at layer {layer_idx}: {_e}")

        # Move to same device as original model
        original_model = original_model.to(next(self.model.parameters()).device)

        # Count parameters
        original_params = sum(p.numel() for p in original_model.parameters())
        logger.info(f"✅ Original params model created: {original_params:,} parameters")

        return original_model

    def _extract_layer_idx_from_param_name(self, param_name: str) -> Optional[int]:
        """Extract layer index from parameter name"""
        import re
        match = re.search(r'layers\.(\d+)\.', param_name)
        if match:
            return int(match.group(1))
        return None
