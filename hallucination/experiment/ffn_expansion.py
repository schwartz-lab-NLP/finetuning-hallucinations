"""FFN capacity expansion: parallel (ConcatenatedFFN) and hidden-widening
(HiddenExpandedFFN) variants, plus the selective-training machinery that
only updates the newly added neurons.
"""

import logging
import torch
import math
import wandb

logger = logging.getLogger(__name__)


class FFNExpansionMixin:
    """FFN capacity expansion: parallel (ConcatenatedFFN) and hidden-widening"""

    def _compute_down_proj_activation_percentage(self):
        """Compute percentage of new down_proj parameters that have non-zero values."""
        if not self.expand_ffn_layers:
            return 0.0

        total_new_params = 0
        non_zero_params = 0

        try:
            if self.ffn_expansion_mode == "hidden":
                # For hidden mode, check the appended slices of down_proj weights
                for name, param in self.model.named_parameters():
                    if "down_proj" in name.lower() and param.requires_grad:
                        # Check if this is a HiddenExpandedFFN parameter
                        for mod in self.model.modules():
                            if hasattr(self, 'HiddenExpandedFFN') and isinstance(mod, self.HiddenExpandedFFN) or type(
                                    mod).__name__ == 'HiddenExpandedFFN':
                                if hasattr(mod, 'down_proj') and mod.down_proj.weight is param:
                                    # This is a HiddenExpandedFFN down_proj, check the new columns
                                    d_ff_old = mod.original_intermediate_size
                                    new_columns = mod.down_proj.weight[:, d_ff_old:]  # [hidden_size, new_neurons]
                                    total_new_params += new_columns.numel()
                                    non_zero_params += (new_columns.abs() > 1e-8).sum().item()
                                    break
            else:
                # For parallel mode, check the new down_proj parameters
                for name, param in self.model.named_parameters():
                    if "down_proj_new" in name.lower() and param.requires_grad:
                        total_new_params += param.numel()
                        non_zero_params += (param.abs() > 1e-8).sum().item()

            if total_new_params == 0:
                return 0.0

            return (non_zero_params / total_new_params) * 100.0

        except Exception as e:
            logger.warning(f"Failed to compute down_proj activation percentage: {e}")
            return 0.0

    def _freeze_non_new_and_rebuild_optimizer(self):
        """Freeze all non-new parameters and rebuild optimizer to train only new params."""
        logger.info("🧊 Freezing all non-new parameters and rebuilding optimizer for new params only")
        # If we were in expand_without_freezing mode, disable it permanently after freeze
        if getattr(self, 'expand_without_freezing', False):
            logger.info("🔒 Disabling expand_without_freezing after freeze trigger to prevent re-enabling base params")
            self.expand_without_freezing = False

        # Debug: count parameters before freezing
        total_params = 0
        new_params = 0
        frozen_params = 0

        for name, param in self.model.named_parameters():
            total_params += 1
            # Strict: only keep the explicit new expansion projections trainable
            is_new_ffn = any(x in name for x in ["gate_proj_new", "up_proj_new", "down_proj_new"])
            if is_new_ffn:
                param.requires_grad = True
                new_params += 1
                logger.info(f"🔓 Keeping NEW param trainable: {name}")
            else:
                param.requires_grad = False
                frozen_params += 1
                logger.info(f"🔒 FREEZING param: {name}")

        logger.info(
            f"📊 Parameter freeze summary: {total_params} total, {new_params} new (trainable), {frozen_params} frozen")
        # Aggressively clear previous optimizer to avoid stale GPU state
        try:
            if hasattr(self, 'optimizer') and self.optimizer is not None:
                # Clear param groups and state to drop references
                for group in list(getattr(self.optimizer, 'param_groups', [])):
                    group['params'].clear()
                if hasattr(self.optimizer, 'state'):
                    self.optimizer.state.clear()
        except Exception:
            pass
        import gc as _gc
        delattr(self, 'optimizer') if hasattr(self, 'optimizer') else None
        _gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        # Rebuild optimizer param groups
        from torch.optim import AdamW
        new_params = [p for n, p in self.model.named_parameters() if p.requires_grad]
        logger.info(f"🔧 Rebuilding optimizer with {len(new_params)} trainable parameters")

        # Debug: list the actual parameter names being used in optimizer
        trainable_param_names = [n for n, p in self.model.named_parameters() if p.requires_grad]
        logger.info(
            f"🔧 Trainable parameter names: {trainable_param_names[:10]}{'...' if len(trainable_param_names) > 10 else ''}")

        # Use appropriate learning rate based on configuration
        if self.use_adam_default_lr:
            # Use Adam's default learning rate for all parameters
            lr = self.learning_rate
        else:
            # Use higher learning rate for new parameters
            lr = self.learning_rate * 5.0

        self.optimizer = AdamW(
            [{"params": new_params, "lr": lr}],
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        # Wrap only the optimizer (do not re-prepare the model mid-training)
        self.optimizer = self.accelerator.prepare(self.optimizer)

        # Final verification
        optimizer_param_count = sum(len(group['params']) for group in self.optimizer.param_groups)
        logger.info(f"✅ Optimizer rebuilt with {optimizer_param_count} parameters")

    def _rebuild_optimizer_after_expansion(self):
        """Rebuild optimizer to include new parameters after delayed FFN expansion (e.g. after self-distill snapshot)."""
        from torch.optim import AdamW
        logger.info("🔧 Rebuilding optimizer after FFN expansion (including new parameters)")
        try:
            if hasattr(self, 'optimizer') and self.optimizer is not None:
                for group in list(getattr(self.optimizer, 'param_groups', [])):
                    group['params'].clear()
                if hasattr(self.optimizer, 'state'):
                    self.optimizer.state.clear()
        except Exception:
            pass
        import gc as _gc
        if hasattr(self, 'optimizer'):
            delattr(self, 'optimizer')
        _gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        # Build param groups (same logic as train_and_monitor)
        new_params = []
        base_params = []
        ffn_params = []
        non_ffn_params = []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            is_new_param = getattr(p, 'is_expanded', False) or any(
                x in n for x in ["gate_proj_new", "up_proj_new", "down_proj_new"])
            is_ffn_param = (is_new_param or
                            any(x in n for x in ["gate_proj", "up_proj", "down_proj"]) or
                            "base_mlp" in n.lower())
            if is_new_param:
                new_params.append(p)
            else:
                base_params.append(p)
            if is_ffn_param:
                ffn_params.append(p)
            else:
                non_ffn_params.append(p)

        param_groups = []
        if self.use_adam_default_lr:
            all_params = new_params + base_params
            if all_params:
                param_groups.append({"params": all_params, "lr": self.learning_rate})
        elif self.higher_lr_for_trainable_ffn:
            if ffn_params:
                param_groups.append({"params": ffn_params, "lr": self.learning_rate * 5.0})
            if non_ffn_params:
                param_groups.append({"params": non_ffn_params, "lr": self.learning_rate})
        elif self.higher_lr_for_new_params:
            if new_params:
                param_groups.append({"params": new_params, "lr": self.learning_rate * 5.0})
            if base_params:
                param_groups.append({"params": base_params, "lr": self.learning_rate})
        else:
            all_params = new_params + base_params
            if all_params:
                param_groups.append({"params": all_params, "lr": self.learning_rate})

        trainable_parameters = [p for p in self.model.parameters() if p.requires_grad]
        if not param_groups and trainable_parameters:
            param_groups = [{"params": trainable_parameters, "lr": self.learning_rate}]

        self.optimizer = AdamW(
            param_groups if param_groups else trainable_parameters,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        self.optimizer = self.accelerator.prepare(self.optimizer)
        optimizer_param_count = sum(len(g['params']) for g in self.optimizer.param_groups)
        logger.info(f"✅ Optimizer rebuilt with {optimizer_param_count} parameters after expansion")

    def _evaluate_neuron_pruning(self):
        """Evaluate which new neurons should be considered pruned based on their group norms."""
        if not self.use_group_sparsity_pruning:
            return

        # Safety check: ensure we have expanded layers
        if not hasattr(self, 'expanded_layers') or not self.expanded_layers:
            return

        total_new_neurons = 0
        pruned_neurons = 0

        # Iterate through expanded layers and evaluate pruning
        for layer_idx in self.expanded_layers:
            layer = self.model.model.layers[layer_idx]
            if not isinstance(layer.mlp, self.ConcatenatedFFN):
                continue

            mlp = layer.mlp
            num_new_neurons = mlp.additional_neurons
            total_new_neurons += num_new_neurons

            # Evaluate each new neuron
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

                # Consider neuron pruned if its group norm is below threshold
                if neuron_group_norm < self.pruning_threshold:
                    pruned_neurons += 1

        # Update pruning statistics
        self.pruning_stats['total_new_neurons'] = total_new_neurons
        self.pruning_stats['pruned_neurons'] = pruned_neurons
        if total_new_neurons > 0:
            self.pruning_stats['pruning_percentage'] = (pruned_neurons / total_new_neurons) * 100.0
        else:
            self.pruning_stats['pruning_percentage'] = 0.0

        # Log pruning statistics
        logger.info(f"🌿 Neuron Pruning Evaluation:")
        logger.info(f"   Total new neurons: {total_new_neurons:,}")
        logger.info(f"   Pruned neurons: {pruned_neurons:,}")
        logger.info(f"   Pruning percentage: {self.pruning_stats['pruning_percentage']:.2f}%")

        # Log to wandb if enabled
        if self.use_wandb:
            wandb.log({
                "pruning/total_new_neurons": total_new_neurons,
                "pruning/pruned_neurons": pruned_neurons,
                "pruning/pruning_percentage": self.pruning_stats['pruning_percentage'],
                "pruning/step": self.pruning_stats['step_count']
            })

    @staticmethod
    def _orthogonal_init_relative_to(num_new: int, dim: int, original_weights: torch.Tensor, device=None, dtype=None):
        """Initialize new weights to be orthogonal to original weights.

        Args:
            num_new: Number of new weight vectors to create
            dim: Dimension of each weight vector
            original_weights: Original weight matrix [num_original, dim]
            device: Device for new weights
            dtype: Dtype for new weights

        Returns:
            New weight matrix [num_new, dim] orthogonal to original_weights
        """
        if device is None:
            device = original_weights.device
        if dtype is None:
            dtype = original_weights.dtype

        # Normalize original weights
        original_normalized = original_weights / (original_weights.norm(dim=-1, keepdim=True) + 1e-8)

        # Generate random vectors
        new_weights = torch.randn(num_new, dim, device=device, dtype=dtype)

        # Project out components parallel to original weights (Gram-Schmidt process)
        for i in range(num_new):
            for orig_vec in original_normalized:
                # Remove component parallel to original vector
                new_weights[i] = new_weights[i] - (new_weights[i] @ orig_vec) * orig_vec

        # Normalize the new weights
        new_weights = new_weights / (new_weights.norm(dim=-1, keepdim=True) + 1e-8)

        # Scale to match typical initialization magnitude
        # Use same scale as kaiming normal
        fan_in = dim
        std = math.sqrt(2.0 / fan_in)
        new_weights = new_weights * std

        return new_weights

    class HiddenExpandedFFN(torch.nn.Module):
        """True widening of base FFN hidden dimension by appending neurons inside the same projections."""

        def __init__(self, base_mlp: torch.nn.Module, additional_neurons: int, use_orthogonal_init: bool = False):
            super().__init__()
            self.act_fn = getattr(base_mlp, 'act_fn', torch.nn.SiLU())
            use_bias = base_mlp.gate_proj.bias is not None

            d_model = base_mlp.gate_proj.in_features
            d_ff_old = base_mlp.gate_proj.out_features
            d_ff_new = d_ff_old + int(additional_neurons)

            # New widened projections
            self.gate_proj = torch.nn.Linear(d_model, d_ff_new, bias=use_bias)
            self.up_proj = torch.nn.Linear(d_model, d_ff_new, bias=use_bias)
            self.down_proj = torch.nn.Linear(d_ff_new, d_model, bias=use_bias)

            # Copy old weights/biases
            with torch.no_grad():
                self.gate_proj.weight[:d_ff_old].copy_(base_mlp.gate_proj.weight)
                self.up_proj.weight[:d_ff_old].copy_(base_mlp.up_proj.weight)
                self.down_proj.weight[:, :d_ff_old].copy_(base_mlp.down_proj.weight)
                if use_bias:
                    self.gate_proj.bias[:d_ff_old].copy_(base_mlp.gate_proj.bias)
                    self.up_proj.bias[:d_ff_old].copy_(base_mlp.up_proj.bias)
                    self.down_proj.bias.copy_(base_mlp.down_proj.bias)

                # Initialize appended rows/cols
                if use_orthogonal_init:
                    # Orthogonal initialization: make new weights orthogonal to original weights
                    # For gate_proj and up_proj: new rows should be orthogonal to original rows
                    # Original weights shape: [d_ff_old, d_model], new weights shape: [additional_neurons, d_model]
                    original_gate = base_mlp.gate_proj.weight  # [d_ff_old, d_model]
                    original_up = base_mlp.up_proj.weight  # [d_ff_old, d_model]

                    # Initialize new gate_proj weights orthogonally
                    new_gate = FFNExpansionMixin._orthogonal_init_relative_to(
                        additional_neurons, d_model, original_gate, device=original_gate.device,
                        dtype=original_gate.dtype)
                    with torch.no_grad():
                        self.gate_proj.weight[d_ff_old:].data.copy_(new_gate)

                    # Initialize new up_proj weights orthogonally
                    new_up = FFNExpansionMixin._orthogonal_init_relative_to(
                        additional_neurons, d_model, original_up, device=original_up.device, dtype=original_up.dtype)
                    with torch.no_grad():
                        self.up_proj.weight[d_ff_old:].data.copy_(new_up)

                    # For down_proj: new columns should be orthogonal to original columns
                    # Original shape: [d_model, d_ff_old], new shape: [d_model, additional_neurons]
                    original_down = base_mlp.down_proj.weight  # [d_model, d_ff_old]
                    new_down = FFNExpansionMixin._orthogonal_init_relative_to(
                        additional_neurons, d_model, original_down.T, device=original_down.device,
                        dtype=original_down.dtype).T
                    with torch.no_grad():
                        self.down_proj.weight[:, d_ff_old:].data.copy_(new_down)
                else:
                    # Standard initialization
                    torch.nn.init.kaiming_normal_(self.gate_proj.weight[d_ff_old:])
                    torch.nn.init.kaiming_normal_(self.up_proj.weight[d_ff_old:])
                    # Initialize new down_proj columns to zero so new neurons don't affect output initially
                    with torch.no_grad():
                        self.down_proj.weight[:, d_ff_old:].zero_()
                if use_bias:
                    torch.nn.init.zeros_(self.gate_proj.bias[d_ff_old:])
                    torch.nn.init.zeros_(self.up_proj.bias[d_ff_old:])

                # Optional mild scaling for stability
                # self.gate_proj.weight[d_ff_old:].mul_(0.01)
                # self.up_proj.weight[d_ff_old:].mul_(0.05)

            # Mirror dropout if present
            self.dropout = getattr(base_mlp, 'dropout', torch.nn.Identity())
            if not isinstance(self.dropout, (torch.nn.Dropout, torch.nn.Identity)):
                self.dropout = torch.nn.Identity()

            # Bookkeeping
            self.original_intermediate_size = d_ff_old
            self.new_intermediate_size = d_ff_new

            # Tag appended parameter slices as expanded
            for tensor in [self.gate_proj.weight, self.up_proj.weight]:
                setattr(tensor[d_ff_old:], 'is_expanded', True)
            setattr(self.down_proj.weight[:, d_ff_old:], 'is_expanded', True)

            # Mark parameters as belonging to hidden expansion for training policy checks
            for p in [self.gate_proj.weight, self.gate_proj.bias, self.up_proj.weight, self.up_proj.bias,
                      self.down_proj.weight, self.down_proj.bias]:
                if p is not None:
                    setattr(p, 'is_hidden_expanded_param', True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
            h = self.dropout(h)
            return self.down_proj(h)

    class ConcatenatedFFN(torch.nn.Module):
        """Dynamic expansion FFN wrapper: concatenates new neurons to existing layers (paper approach)."""

        def __init__(self, base_mlp: torch.nn.Module, additional_neurons: int, use_orthogonal_init: bool = False):
            super().__init__()
            # Store base_mlp directly and manually register its parameters
            self.base_mlp = base_mlp
            # Freeze base
            for p in self.base_mlp.parameters():
                p.requires_grad = False
            hidden_size = self.base_mlp.gate_proj.in_features
            original_intermediate_size = self.base_mlp.gate_proj.out_features
            new_intermediate_size = original_intermediate_size + additional_neurons
            act_fn = getattr(self.base_mlp, 'act_fn', torch.nn.SiLU())
            self.act_fn = act_fn

            use_bias = (self.base_mlp.gate_proj.bias is not None)
            self.gate_proj_new = torch.nn.Linear(hidden_size, additional_neurons, bias=use_bias)
            self.up_proj_new = torch.nn.Linear(hidden_size, additional_neurons, bias=use_bias)
            self.down_proj_new = torch.nn.Linear(additional_neurons, hidden_size, bias=use_bias)

            # # Create new weight matrices that extend the original ones
            # # gate_proj: [hidden_size, original_intermediate] -> [hidden_size, new_intermediate]
            # self.gate_proj_new = torch.nn.Linear(hidden_size, additional_neurons, bias=True)
            # # up_proj: [hidden_size, original_intermediate] -> [hidden_size, new_intermediate]
            # self.up_proj_new = torch.nn.Linear(hidden_size, additional_neurons, bias=True)
            # # down_proj: [original_intermediate, hidden_size] -> [new_intermediate, hidden_size]
            # self.down_proj_new = torch.nn.Linear(additional_neurons, hidden_size, bias=True)

            # Initialize new weights
            if use_orthogonal_init:
                # Orthogonal initialization: make new weights orthogonal to original weights
                original_gate = self.base_mlp.gate_proj.weight  # [d_ff_old, hidden_size]
                original_up = self.base_mlp.up_proj.weight  # [d_ff_old, hidden_size]

                # Initialize new gate_proj weights orthogonally
                new_gate = FFNExpansionMixin._orthogonal_init_relative_to(
                    additional_neurons, hidden_size, original_gate, device=original_gate.device,
                    dtype=original_gate.dtype)
                with torch.no_grad():
                    self.gate_proj_new.weight.data.copy_(new_gate)

                # Initialize new up_proj weights orthogonally
                new_up = FFNExpansionMixin._orthogonal_init_relative_to(
                    additional_neurons, hidden_size, original_up, device=original_up.device, dtype=original_up.dtype)
                with torch.no_grad():
                    self.up_proj_new.weight.data.copy_(new_up)

                # For down_proj: new rows should be orthogonal to original rows
                original_down = self.base_mlp.down_proj.weight  # [hidden_size, d_ff_old]
                new_down = FFNExpansionMixin._orthogonal_init_relative_to(
                    additional_neurons, hidden_size, original_down.T, device=original_down.device,
                    dtype=original_down.dtype).T
                with torch.no_grad():
                    self.down_proj_new.weight.data.copy_(new_down)
            else:
                # Standard initialization
                torch.nn.init.kaiming_normal_(self.gate_proj_new.weight, a=0.0, mode='fan_in', nonlinearity='relu')
                torch.nn.init.kaiming_normal_(self.up_proj_new.weight, a=0.0, mode='fan_in', nonlinearity='relu')
                # Prefer tiny random init to avoid 1-step cold start; set to zeros for exact t=0 if desired
                torch.nn.init.zeros_(self.down_proj_new.weight)
            if use_bias:
                torch.nn.init.zeros_(self.gate_proj_new.bias)
                torch.nn.init.zeros_(self.up_proj_new.bias)
                torch.nn.init.zeros_(self.down_proj_new.bias)
            # Post-init scaling (helps stabilize early training)
            # Skip scaling if using orthogonal init (already properly scaled)
            if not use_orthogonal_init:
                with torch.no_grad():
                    self.gate_proj_new.weight.mul_(0.01)
                    self.up_proj_new.weight.mul_(0.05)
                # Optional: for GLU with sigmoid gate, start more "closed"
                if use_bias and isinstance(self.act_fn, torch.nn.Sigmoid):
                    self.gate_proj_new.bias.fill_(-1.0)

            self.additional_neurons = additional_neurons
            self.original_intermediate_size = original_intermediate_size
            self.new_intermediate_size = new_intermediate_size
            # Tag only newly added parameters for robust selection/grouping
            for _p in [self.gate_proj_new.weight, self.gate_proj_new.bias,
                       self.up_proj_new.weight, self.up_proj_new.bias,
                       self.down_proj_new.weight, self.down_proj_new.bias]:
                if _p is not None:
                    setattr(_p, 'is_expanded', True)
            setattr(self, 'is_expanded_module', True)
            # Optional dropout to mirror base FFN behavior if present
            _dropout_p = 0.0
            if hasattr(self.base_mlp, 'dropout') and isinstance(self.base_mlp.dropout, torch.nn.Dropout):
                _dropout_p = float(getattr(self.base_mlp.dropout, 'p', 0.0))
            self.new_dropout = torch.nn.Dropout(_dropout_p) if _dropout_p > 0.0 else torch.nn.Identity()

            # Move new layers to the same device and dtype as base_mlp
            device = next(self.base_mlp.parameters()).device
            dtype = next(self.base_mlp.parameters()).dtype
            self.gate_proj_new = self.gate_proj_new.to(device=device, dtype=dtype)
            self.up_proj_new = self.up_proj_new.to(device=device, dtype=dtype)
            self.down_proj_new = self.down_proj_new.to(device=device, dtype=dtype)

        # Removed named_parameters override to match v1 behavior
        # This prevents base_mlp parameters from being exposed, keeping them trainable

        def forward(self, x):
            # Original FFN path (frozen)
            base_gate = self.act_fn(self.base_mlp.gate_proj(x))  # [batch, seq, original_intermediate]
            base_up = self.base_mlp.up_proj(x)  # [batch, seq, original_intermediate]
            base_intermediate = base_gate * base_up  # [batch, seq, original_intermediate]
            base_out = self.base_mlp.down_proj(base_intermediate)  # [batch, seq, hidden_size]

            # New neurons path (trainable)
            new_gate = self.act_fn(self.gate_proj_new(x))  # [batch, seq, additional_neurons]
            new_up = self.up_proj_new(x)  # [batch, seq, additional_neurons]
            new_intermediate = new_gate * new_up  # [batch, seq, additional_neurons]
            new_intermediate = self.new_dropout(new_intermediate)
            # Basic shape assertions (debug safety)
            assert new_intermediate.shape[-1] == self.additional_neurons
            new_out = self.down_proj_new(new_intermediate)  # [batch, seq, hidden_size]

            # Return the sum of outputs (equivalent to concatenation + projection)
            return base_out + new_out

    def _concatenate_ffn_layers_and_selective_training(self):
        """Replace MLPs with ConcatenatedFFN to match paper's dynamic expansion approach."""
        if self.ffn_expansion_mode == "parallel":
            logger.info("🔧 Applying FFN expansion [mode=parallel]: concatenate new neurons to existing layers")
        else:
            logger.info("🔧 Applying FFN expansion [mode=hidden]: widen inner dimension inside existing FFN")
        # Provide class on self for isinstance checks elsewhere
        if not hasattr(self, 'ConcatenatedFFN'):
            # Bind the inner class defined above to self for isinstance checks elsewhere
            _cls = globals().get('ConcatenatedFFN', None)
            if _cls is not None:
                self.ConcatenatedFFN = _cls
        # Bind HiddenExpandedFFN if available
        if not hasattr(self, 'HiddenExpandedFFN'):
            _hcls = globals().get('HiddenExpandedFFN', None)
            if _hcls is not None:
                self.HiddenExpandedFFN = _hcls
        # If two-stage freeze is requested for later, ensure all params are trainable initially
        if self.freeze_non_new_after_epochs is not None:
            for name, param in self.model.named_parameters():
                param.requires_grad = True
        ffn_expansion_factor = getattr(self, 'ffn_expansion_factor', 1.0)
        ffn_layers_to_expand = getattr(self, 'ffn_layers_to_expand', None)
        if ffn_expansion_factor <= 0:
            logger.warning("FFN expansion factor must be > 0, skipping split FFN")
            return
        expanded_layers = set()
        original_sizes = {}
        total_expanded_params = 0
        total_frozen_params = 0
        # If user didn't specify explicit layers to expand, use convenience selection or default to all layers
        if ffn_layers_to_expand is None:
            try:
                total_layers = len(self.model.model.layers)
                # Default: expand all layers
                ffn_layers_to_expand = list(range(total_layers))

                # Allow convenience flags to override the default
                if getattr(self, 'ffn_expand_first_n_layers', None) is not None:
                    n = max(0, int(self.ffn_expand_first_n_layers))
                    ffn_layers_to_expand = list(range(min(n, total_layers)))
                    logger.info(f"FFN expansion layer selection (first N): first {n} layers = {ffn_layers_to_expand}")
                elif getattr(self, 'ffn_expand_first_fraction', None) is not None:
                    frac = float(self.ffn_expand_first_fraction)
                    if frac <= 0:
                        ffn_layers_to_expand = []
                        logger.info(f"FFN expansion layer selection (fraction): {frac} -> no layers")
                    else:
                        if frac > 1.0:
                            frac = 1.0
                        n = max(0, int(math.ceil(frac * total_layers)))
                        ffn_layers_to_expand = list(range(min(n, total_layers)))
                        logger.info(
                            f"FFN expansion layer selection (fraction): {frac} -> first {n} layers = {ffn_layers_to_expand}")
                else:
                    logger.info(
                        f"FFN expansion layer selection (default): all {total_layers} layers = {ffn_layers_to_expand}")
            except Exception as _sel_err:
                logger.warning(f"FFN expansion selection failed, falling back to all layers: {_sel_err}")
                ffn_layers_to_expand = list(range(len(self.model.model.layers)))

        for layer_idx, layer in enumerate(self.model.model.layers):
            # Skip if already concatenated
            if self.ffn_expansion_mode == "parallel" and isinstance(getattr(layer, 'mlp', None), self.ConcatenatedFFN):
                continue
            if ffn_layers_to_expand is not None and layer_idx not in ffn_layers_to_expand:
                continue
            mlp = layer.mlp
            current_intermediate_size = mlp.gate_proj.out_features
            hidden_size = mlp.gate_proj.in_features
            new_intermediate_size = int(current_intermediate_size * (1 + ffn_expansion_factor))
            additional_neurons = new_intermediate_size - current_intermediate_size
            if additional_neurons <= 0:
                continue
            if self.ffn_expansion_mode == "parallel":
                layer.mlp = self.ConcatenatedFFN(mlp, additional_neurons, use_orthogonal_init=self.use_orthogonal_init)
                expanded_layers.add(layer_idx)
                original_sizes[layer_idx] = current_intermediate_size
                total_expanded_params += additional_neurons * hidden_size * 3
                total_frozen_params += current_intermediate_size * hidden_size * 3
            else:
                # Hidden widening mode
                widened = self.HiddenExpandedFFN(mlp, additional_neurons, use_orthogonal_init=self.use_orthogonal_init)
                # Move to same device/dtype as base
                device = next(mlp.parameters()).device
                dtype = next(mlp.parameters()).dtype
                widened.to(device=device, dtype=dtype)
                layer.mlp = widened
                logger.info(
                    f"🔁 Layer {layer_idx}: HiddenExpandedFFN applied {current_intermediate_size} -> {widened.new_intermediate_size} (+{additional_neurons})")
                expanded_layers.add(layer_idx)
                original_sizes[layer_idx] = current_intermediate_size
                total_expanded_params += additional_neurons * hidden_size * 3
                total_frozen_params += current_intermediate_size * hidden_size * 3

                # Training policy for hidden mode
                if not self.expand_without_freezing:
                    # Apply gradient masks to train only appended slices
                    d_ff_old = current_intermediate_size
                    d_ff_new = widened.new_intermediate_size
                    # gate_proj weight mask [d_ff_new, d_model]
                    mask_gate = torch.zeros_like(widened.gate_proj.weight)
                    mask_gate[d_ff_old:] = 1.0
                    widened.gate_proj.weight.register_hook(lambda g, m=mask_gate: g * m)
                    if widened.gate_proj.bias is not None:
                        bmask = torch.zeros_like(widened.gate_proj.bias)
                        bmask[d_ff_old:] = 1.0
                        widened.gate_proj.bias.register_hook(lambda g, m=bmask: g * m)
                    # up_proj weight mask
                    mask_up = torch.zeros_like(widened.up_proj.weight)
                    mask_up[d_ff_old:] = 1.0
                    widened.up_proj.weight.register_hook(lambda g, m=mask_up: g * m)
                    if widened.up_proj.bias is not None:
                        bmask2 = torch.zeros_like(widened.up_proj.bias)
                        bmask2[d_ff_old:] = 1.0
                        widened.up_proj.bias.register_hook(lambda g, m=bmask2: g * m)
                    # down_proj weight mask [d_model, d_ff_new] (mask new columns)
                    mask_down = torch.zeros_like(widened.down_proj.weight)
                    mask_down[:, d_ff_old:] = 1.0
                    widened.down_proj.weight.register_hook(lambda g, m=mask_down: g * m)
                    # Bias of down_proj remains fully trainable (small impact), leave as-is
                else:
                    # Ensure all widened params are trainable when expand_without_freezing=True
                    for p in widened.parameters():
                        p.requires_grad = True
        self.expanded_layers = expanded_layers
        self.original_sizes = original_sizes
        if self.ffn_expansion_mode == "parallel":
            logger.info("✅ FFN expansion summary [mode=parallel]:")
            logger.info(f"   Extra (trainable) parameters: {total_expanded_params:,}")
            logger.info(f"   Base (frozen) parameters: {total_frozen_params:,}")
        else:
            logger.info("✅ FFN expansion summary [mode=hidden]:")
            logger.info(f"   Appended neurons (per-layer): {sorted(list(original_sizes.keys()))}")
            logger.info(f"   Total appended params (approx): {total_expanded_params:,}")
        if self.ffn_expansion_mode == "hidden" and len(expanded_layers) == 0:
            logger.error("❌ Hidden expansion selected but no layers were widened (additional_neurons <= 0 everywhere?)")
        # Ensure training policy based on expand_without_freezing flag and expansion mode
        if self.ffn_expansion_mode == "parallel":
            if self.expand_without_freezing:
                logger.info(
                    "🔧 Concatenated FFN with expand_without_freezing: training ALL parameters (full fine-tuning)")
                # Set ALL parameters to trainable for true full fine-tuning (match hidden mode behavior)
                for param in self.model.parameters():
                    param.requires_grad = True
            else:
                logger.info("🔧 Concatenated FFN with selective training: training only QKV + new FFN (base FFN frozen)")
                for name, param in self.model.named_parameters():
                    lname = name.lower()
                    if any(x in lname for x in ["q_proj", "k_proj", "v_proj"]):
                        param.requires_grad = True
                    elif any(x in lname for x in ["gate_proj_new", "up_proj_new", "down_proj_new"]):
                        param.requires_grad = True
                    elif ("base_mlp" in lname):
                        param.requires_grad = False  # Freeze base FFN weights
                    elif 'embed_tokens' in lname or 'word_embeddings' in lname:
                        param.requires_grad = False  # Still freeze embeddings
                    elif 'lm_head' in lname:
                        param.requires_grad = bool(
                            getattr(self, 'keep_lm_head_trainable', False))  # Default to False like LoRA
                    else:
                        param.requires_grad = True  # Train everything else
        else:
            # Hidden widening mode training policy
            if self.expand_without_freezing:
                logger.info("🔧 Hidden FFN with expand_without_freezing: training ALL parameters (full fine-tuning)")
                # Set ALL parameters to trainable for true full fine-tuning
                for param in self.model.parameters():
                    param.requires_grad = True
            else:
                logger.info(
                    "🔧 Hidden FFN selective: training ONLY appended slices via grad masks + QKV; old slices frozen")
                for mod in self.model.modules():
                    if hasattr(self, 'HiddenExpandedFFN') and isinstance(mod, self.HiddenExpandedFFN) or type(
                            mod).__name__ == 'HiddenExpandedFFN':
                        for p in mod.parameters():
                            p.requires_grad = True  # keep params live for masked grads
                for name, param in self.model.named_parameters():
                    lname = name.lower()
                    if any(x in lname for x in ["q_proj", "k_proj", "v_proj"]):
                        param.requires_grad = True
                    elif 'embed_tokens' in lname or 'word_embeddings' in lname:
                        param.requires_grad = False
                    elif 'lm_head' in lname:
                        param.requires_grad = bool(getattr(self, 'keep_lm_head_trainable', False))

        # If explicit trainable parameter groups are provided, override all above policies
        if self.trainable_parameter_groups is not None:
            logger.info(f"🔧 Overriding training policy with explicit groups: {self.trainable_parameter_groups}")
            groups = set(g.lower() for g in self.trainable_parameter_groups)
            # Freeze all first
            for _, param in self.model.named_parameters():
                param.requires_grad = False

            # Helper to detect if param is FFN base (non-new)
            def is_base_ffn(lname: str) -> bool:
                if "base_mlp" in lname:
                    return True
                if ("mlp." in lname) and any(x in lname for x in ["gate_proj", "up_proj", "down_proj"]) and (
                        "_new" not in lname):
                    return True
                return False

            # Unfreeze only requested groups
            for name, param in self.model.named_parameters():
                lname = name.lower()
                train_it = False
                if ("qkv" in groups) and any(x in lname for x in ["q_proj", "k_proj", "v_proj"]):
                    train_it = True
                elif ("q_proj" in groups) and ("q_proj" in lname):
                    train_it = True
                elif ("k_proj" in groups) and ("k_proj" in lname):
                    train_it = True
                elif ("v_proj" in groups) and ("v_proj" in lname):
                    train_it = True
                elif ("gate_proj" in groups) and ("gate_proj" in lname):
                    train_it = True
                elif ("up_proj" in groups) and ("up_proj" in lname):
                    train_it = True
                elif ("down_proj" in groups) and ("down_proj" in lname):
                    train_it = True
                elif ("attention_output" in groups) and ("o_proj" in lname):
                    train_it = True
                elif ("new_ffn" in groups):
                    # Parallel mode: explicit *_new params
                    if any(x in lname for x in ["gate_proj_new", "up_proj_new", "down_proj_new"]):
                        train_it = True
                    # Hidden mode: unfreeze widened module params; grad masks keep base slices frozen
                    elif self.ffn_expansion_mode == "hidden":
                        # Mark to enable after loop via module traversal
                        pass
                elif ("base_ffn" in groups) and is_base_ffn(lname):
                    train_it = True
                elif ("lm_head" in groups) and ("lm_head" in lname):
                    train_it = True
                elif ("embeddings" in groups) and ("embed_tokens" in lname or "word_embeddings" in lname):
                    train_it = True
                elif ("lm_head" in groups) and ("embed_tokens" in lname or "word_embeddings" in lname):
                    # Handle tied weights: lm_head is often tied to embeddings
                    train_it = True
                elif "other" in groups:
                    # Other = anything not matched above
                    if not (any(x in lname for x in ["q_proj", "k_proj", "v_proj"]) or
                            ("o_proj" in lname) or
                            any(x in lname for x in ["gate_proj_new", "up_proj_new", "down_proj_new"]) or
                            is_base_ffn(lname) or
                            ("lm_head" in lname) or
                            ("embed_tokens" in lname or "word_embeddings" in lname)):
                        train_it = True
                if train_it:
                    param.requires_grad = True

            # Hidden mode support for 'new_ffn': enable widened module params (masks handle slices)
            if ("new_ffn" in groups) and (self.ffn_expansion_mode == "hidden"):
                for mod in self.model.modules():
                    if (hasattr(self, 'HiddenExpandedFFN') and isinstance(mod, self.HiddenExpandedFFN)) or (
                            type(mod).__name__ == 'HiddenExpandedFFN'):
                        for p in mod.parameters():
                            p.requires_grad = True

            # Handle lm_head module directly (not in model.named_parameters())
            if "lm_head" in groups and hasattr(self.model, 'lm_head'):
                for p in self.model.lm_head.parameters():
                    p.requires_grad = True

        # Runtime validations with debug logging
        logger.info("🔍 DEBUG: Detailed parameter counting validation...")

        base_grads = 0
        new_grads = 0
        qkv_grads = 0
        lm_head_grads = 0
        embed_grads = 0
        other_grads = 0

        if self.ffn_expansion_mode == "hidden":
            # Slice-aware counting for widened FFN
            for layer_idx, layer in enumerate(self.model.model.layers):
                mlp = getattr(layer, 'mlp', None)
                if mlp is None:
                    continue
                if type(mlp).__name__ == 'HiddenExpandedFFN' or (
                        hasattr(self, 'HiddenExpandedFFN') and isinstance(mlp, self.HiddenExpandedFFN)):
                    d_model = mlp.gate_proj.in_features
                    d_ff_old = getattr(mlp, 'original_intermediate_size', mlp.gate_proj.out_features)
                    d_ff_new = getattr(mlp, 'new_intermediate_size', mlp.gate_proj.out_features)
                    add = max(0, d_ff_new - d_ff_old)
                    # QKV counted elsewhere
                    # Count new slices always; base slices only if expand_without_freezing
                    if add > 0:
                        new_grads += add * d_model * 3
                        # include bias new terms if present for gate/up
                        if mlp.gate_proj.bias is not None:
                            new_grads += add * 2
                    if self.expand_without_freezing:
                        base_grads += d_ff_old * d_model * 3
                        if mlp.gate_proj.bias is not None:
                            base_grads += d_ff_old * 2
                # else non-expanded layer: base counted as 0 (unchanged)

            # Count other trainables
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                lname = name.lower()
                if any(x in lname for x in ["q_proj", "k_proj", "v_proj"]):
                    qkv_grads += param.numel()
                elif 'lm_head' in lname:
                    lm_head_grads += param.numel()
                elif 'embed_tokens' in lname or 'word_embeddings' in lname:
                    embed_grads += param.numel()
                else:
                    # Exclude widened FFN tensors already accounted for above by structure
                    if not any(k in lname for k in ["gate_proj", "up_proj", "down_proj"]):
                        other_grads += param.numel()
        else:
            # Original name-based counting for parallel mode
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    param_count = param.numel()
                    lname = name.lower()
                    if "base_mlp" in lname:
                        base_grads += param_count
                    elif any(x in lname for x in ["gate_proj_new", "up_proj_new", "down_proj_new"]):
                        new_grads += param_count
                    elif any(x in lname for x in ["q_proj", "k_proj", "v_proj"]):
                        qkv_grads += param_count
                    elif "lm_head" in lname:
                        lm_head_grads += param_count
                    elif "embed_tokens" in lname or "word_embeddings" in lname:
                        embed_grads += param_count
                    else:
                        other_grads += param_count

        total_validation = base_grads + new_grads + qkv_grads + lm_head_grads + embed_grads + other_grads
        logger.info(
            f"🔍 DEBUG: Validation totals - Base: {base_grads:,}, New: {new_grads:,}, QKV: {qkv_grads:,}, LM: {lm_head_grads:,}, Embed: {embed_grads:,}, Other: {other_grads:,}, Total: {total_validation:,}")

        if self.expand_without_freezing:
            logger.info(f"🔎 Validation - base FFN trainable params: {base_grads:,} (expected > 0)")
            logger.info(f"🔎 Validation - new FFN trainable params: {new_grads:,}")
            logger.info(f"🔎 Validation - QKV trainable params: {qkv_grads:,}")
            if base_grads == 0:
                logger.error("❌ Base FFN tensors should be trainable with expand_without_freezing=True")
        else:
            logger.info(f"🔎 Validation - base FFN trainable params: {base_grads:,} (expected 0)")
            logger.info(f"🔎 Validation - new FFN trainable params: {new_grads:,}")
            logger.info(f"🔎 Validation - QKV trainable params: {qkv_grads:,}")
            if base_grads != 0:
                logger.error("❌ Base FFN tensors incorrectly marked trainable")
        return

    def _expand_ffn_layers_and_selective_training(self):
        """Legacy expansion entrypoint - redirected to Concatenated FFN for paper approach."""
        return self._concatenate_ffn_layers_and_selective_training()

        # Get expansion parameters
        ffn_expansion_factor = getattr(self, 'ffn_expansion_factor', 1.0)  # e.g., 1.0 = double the size
        ffn_layers_to_expand = getattr(self, 'ffn_layers_to_expand', None)  # None = all layers

        if ffn_expansion_factor <= 0:
            logger.warning("FFN expansion factor must be > 0, skipping expansion")
            return

        total_expanded_params = 0
        total_frozen_params = 0

        # Track which layers were expanded and their original sizes
        expanded_layers = set()
        original_sizes = {}

        # Iterate through all layers
        for layer_idx, layer in enumerate(self.model.model.layers):
            # Check if we should expand this layer
            if ffn_layers_to_expand is not None and layer_idx not in ffn_layers_to_expand:
                continue

            # Get the MLP module
            mlp = layer.mlp

            # Get current dimensions
            current_intermediate_size = mlp.gate_proj.out_features
            current_hidden_size = mlp.gate_proj.in_features

            # Calculate new intermediate size
            # ffn_expansion_factor should be the ADDITIONAL factor (e.g., 1.0 = double, 0.5 = 50% increase)
            new_intermediate_size = int(current_intermediate_size * (1 + ffn_expansion_factor))
            additional_neurons = new_intermediate_size - current_intermediate_size

            if additional_neurons <= 0:
                logger.warning(f"Layer {layer_idx}: No expansion needed (factor: {ffn_expansion_factor})")
                continue

            logger.info(
                f"🔧 Expanding layer {layer_idx}: {current_intermediate_size} -> {new_intermediate_size} neurons (+{additional_neurons})")

            # Track this layer as expanded
            expanded_layers.add(layer_idx)
            original_sizes[layer_idx] = current_intermediate_size

            # Expand gate_proj (input projection)
            old_gate_proj = mlp.gate_proj
            new_gate_proj = torch.nn.Linear(current_hidden_size, new_intermediate_size,
                                            bias=old_gate_proj.bias is not None)

            # Initialize new weights with small random values
            with torch.no_grad():
                new_gate_proj.weight[:current_intermediate_size] = old_gate_proj.weight
                if old_gate_proj.bias is not None:
                    new_gate_proj.bias[:current_intermediate_size] = old_gate_proj.bias

                # Initialize new neurons with small random values
                new_gate_proj.weight[current_intermediate_size:] = torch.randn_like(
                    new_gate_proj.weight[current_intermediate_size:]
                ) * 0.02
                if old_gate_proj.bias is not None:
                    new_gate_proj.bias[current_intermediate_size:] = torch.zeros_like(
                        new_gate_proj.bias[current_intermediate_size:]
                    )

            # Replace the layer
            mlp.gate_proj = new_gate_proj

            # Expand up_proj (input projection)
            old_up_proj = mlp.up_proj
            new_up_proj = torch.nn.Linear(current_hidden_size, new_intermediate_size, bias=old_up_proj.bias is not None)

            with torch.no_grad():
                new_up_proj.weight[:current_intermediate_size] = old_up_proj.weight
                if old_up_proj.bias is not None:
                    new_up_proj.bias[:current_intermediate_size] = old_up_proj.bias

                # Initialize new neurons with small random values
                new_up_proj.weight[current_intermediate_size:] = torch.randn_like(
                    new_up_proj.weight[current_intermediate_size:]
                ) * 0.02
                if old_up_proj.bias is not None:
                    new_up_proj.bias[current_intermediate_size:] = torch.zeros_like(
                        new_up_proj.bias[current_intermediate_size:]
                    )

            mlp.up_proj = new_up_proj

            # Expand down_proj (output projection)
            old_down_proj = mlp.down_proj
            new_down_proj = torch.nn.Linear(new_intermediate_size, current_hidden_size,
                                            bias=old_down_proj.bias is not None)

            with torch.no_grad():
                new_down_proj.weight[:, :current_intermediate_size] = old_down_proj.weight
                if old_down_proj.bias is not None:
                    new_down_proj.bias = old_down_proj.bias

                # Initialize new connections with small random values
                new_down_proj.weight[:, current_intermediate_size:] = torch.randn_like(
                    new_down_proj.weight[:, current_intermediate_size:]
                ) * 0.02

            mlp.down_proj = new_down_proj

            # Count parameters
            total_expanded_params += (additional_neurons * current_hidden_size * 3)  # gate, up, down projections

        # Now implement selective training based on expand_without_freezing flag
        if self.expand_without_freezing:
            logger.info("🔧 Implementing expansion without freezing: training ALL parameters (no freezing)")
        else:
            logger.info(
                "🔧 Implementing selective training: training only QKV + new neurons (freezing original FFN weights)")

        # Store original sizes for comparison (already populated above)

        for name, param in self.model.named_parameters():
            # Always train QKV projections
            if any(x in name.lower() for x in ["q_proj", "k_proj", "v_proj"]):
                param.requires_grad = True
                continue

            # For FFN layers, check if they were expanded
            if any(x in name.lower() for x in ["gate_proj", "up_proj", "down_proj"]):
                # Check if this layer should be expanded
                layer_idx = self._extract_layer_idx_from_param_name(name)
                if ffn_layers_to_expand is not None and (layer_idx is None or layer_idx not in ffn_layers_to_expand):
                    # This layer wasn't expanded, freeze it
                    param.requires_grad = False
                    total_frozen_params += param.numel()
                    continue

                # Check if this layer was actually expanded
                if layer_idx is not None and layer_idx in expanded_layers:
                    # This layer was expanded
                    if self.expand_without_freezing:
                        # Train all FFN weights (original + new)
                        param.requires_grad = True
                        logger.info(f"   Training all FFN weights (original + new): {name}")
                    else:
                        # Train only new neurons (selective training)
                        original_size = original_sizes[layer_idx]
                        # Determine device - check both parameter device and accelerator device
                        param_device = getattr(param, 'device', None)
                        param_device_type = str(param_device.type) if param_device is not None else 'cpu'

                        # Also check accelerator device (this is the target device)
                        accelerator_device = str(self.accelerator.device.type) if hasattr(self.accelerator,
                                                                                          'device') else 'cpu'

                        # Use CUDA masking if either the parameter is on CUDA or the accelerator target is CUDA
                        is_cuda = (param_device_type == 'cuda') or (accelerator_device == 'cuda')

                        # Debug device detection
                        logger.debug(
                            f"Parameter {name}: param_device={param_device_type}, accelerator_device={accelerator_device}, is_cuda={is_cuda}")

                        if is_cuda:
                            # Apply gradient masking on CUDA to update only new neurons and their connections
                            try:
                                # Weight tensors
                                if name.endswith('.weight'):
                                    # Create boolean mask with True for entries connected to new neurons
                                    if 'down_proj' in name:
                                        # down_proj: [hidden, intermediate]; new neurons are additional columns
                                        mask = torch.zeros(param.shape, dtype=torch.bool, device=param_device)
                                        mask[:, original_size:] = True
                                    else:
                                        # gate_proj/up_proj: [intermediate, hidden]; new neurons are additional rows
                                        mask = torch.zeros(param.shape, dtype=torch.bool, device=param_device)
                                        mask[original_size:, :] = True

                                    # Register hook to zero gradients on old weights
                                    def _mask_grad(grad, mask=mask):
                                        # Ensure mask is on the same device as gradient
                                        mask_on_device = mask.to(device=grad.device, dtype=grad.dtype)
                                        return grad.mul(mask_on_device)

                                    param.register_hook(_mask_grad)
                                    param.requires_grad = True
                                    logger.info(
                                        f"   CUDA mask applied for new-neuron connections: {name} (masking old weights)")
                                # Bias tensors
                                elif name.endswith('.bias'):
                                    # gate_proj/up_proj bias grew to intermediate size; only new bias elements should train
                                    if ('gate_proj' in name or 'up_proj' in name) and param.numel() > original_size:
                                        bias_mask = torch.zeros_like(param, dtype=torch.bool, device=param_device)
                                        bias_mask[original_size:] = True

                                        def _mask_bias_grad(grad, mask=bias_mask):
                                            # Ensure mask is on the same device as gradient
                                            mask_on_device = mask.to(device=grad.device, dtype=grad.dtype)
                                            return grad.mul(mask_on_device)

                                        param.register_hook(_mask_bias_grad)
                                        param.requires_grad = True
                                        logger.info(f"   CUDA mask applied for new-neuron bias: {name}")
                                    else:
                                        # down_proj bias (output hidden) not expanded; freeze entirely
                                        param.requires_grad = False
                                        total_frozen_params += param.numel()
                                        logger.info(f"   Freezing non-expanded bias: {name}")
                                else:
                                    # Any other tensor in FFN (shouldn't occur)
                                    param.requires_grad = False
                                    total_frozen_params += param.numel()
                                    logger.info(f"   Freezing unknown FFN tensor: {name}")
                            except Exception as cuda_mask_err:
                                # Fallback to full-layer training if masking fails unexpectedly
                                logger.warning(
                                    f"   CUDA masking failed for {name}: {cuda_mask_err}; training entire expanded tensor")
                                param.requires_grad = True
                        else:
                            # Non-CUDA devices (e.g., MPS/CPU): fallback to training entire expanded layer
                            new_size = param.shape[0] if "down_proj" in name else param.shape[1]
                            param.requires_grad = True
                            logger.info(
                                f"   Training expanded FFN layer (non-CUDA selective mode): {name} (original: {original_size}, new: {new_size - original_size})")
                else:
                    # This layer wasn't expanded, freeze it
                    param.requires_grad = False
                    total_frozen_params += param.numel()
                    logger.info(f"   Freezing non-expanded FFN layer: {name}")
            else:
                # For non-FFN parameters, check expand_without_freezing flag
                if self.expand_without_freezing:
                    # Train everything
                    param.requires_grad = True
                    logger.info(f"   Training all parameters: {name}")
                else:
                    # Freeze everything except QKV (already handled above)
                    param.requires_grad = False
                    total_frozen_params += param.numel()

        logger.info(f"✅ FFN expansion completed:")
        logger.info(f"   Expanded parameters: {total_expanded_params:,}")
        logger.info(f"   Frozen parameters: {total_frozen_params:,}")
        if self.expand_without_freezing:
            logger.info(f"   Training: ALL parameters (no freezing)")
        else:
            logger.info(f"   Training: QKV + new neurons only (original FFN weights frozen)")

        # Debug: Count trainable parameters after expansion
        # Note: For gradient-masked parameters, we need to count only the parameters that will actually receive gradients
        trainable_after_expansion = 0
        total_after_expansion = sum(p.numel() for p in self.model.parameters())

        # Count QKV parameters (always trainable)
        qkv_params = 0
        for name, param in self.model.named_parameters():
            if any(x in name.lower() for x in ["q_proj", "k_proj", "v_proj"]) and param.requires_grad:
                qkv_params += param.numel()

        # Count new FFN neurons (only the new neurons, not the entire expanded tensors)
        new_ffn_params = 0
        for layer_idx in expanded_layers:
            if layer_idx in original_sizes:
                original_size = original_sizes[layer_idx]
                # Count only the new neurons: additional_neurons * hidden_size * 3
                additional_neurons = 18  # This is what we're adding per layer
                new_ffn_params += additional_neurons * 4096 * 3  # hidden_size = 4096, 3 FFN layers

        # Count other trainable parameters (non-QKV, non-FFN)
        other_trainable = 0
        for name, param in self.model.named_parameters():
            if param.requires_grad and not any(
                    x in name.lower() for x in ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]):
                other_trainable += param.numel()

        trainable_after_expansion = qkv_params + new_ffn_params + other_trainable

        logger.info(
            f"🔍 After FFN expansion: {trainable_after_expansion:,} / {total_after_expansion:,} parameters trainable")
        logger.info(f"   QKV parameters: {qkv_params:,}")
        logger.info(f"   New FFN neurons: {new_ffn_params:,}")
        logger.info(f"   Other trainable: {other_trainable:,}")
        logger.info(f"   Total frozen: {total_frozen_params:,}")

        if trainable_after_expansion == 0:
            logger.error("❌ CRITICAL: No trainable parameters after FFN expansion!")
            logger.error("🔍 This suggests the selective training logic failed")
            # Show some parameter details
            trainable_params = [name for name, param in self.model.named_parameters() if param.requires_grad]
            logger.error(f"🔍 Trainable parameter names: {trainable_params[:5]}...")
            if len(trainable_params) == 0:
                logger.error("🔍 No trainable parameters found!")
