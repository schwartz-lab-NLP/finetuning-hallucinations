"""Fine-tuning loops, streaming trainers and dynamic batch sizing.
"""

import logging
import torch
import os
import gc
import random
import numpy as np
import math
import pyarrow.parquet as pq
import datetime
from tqdm import tqdm
import time
from torch.utils.data import Dataset as TorchDataset
from typing import List, Dict
from transformers import DataCollatorForLanguageModeling
import matplotlib.pyplot as plt
import wandb
from ..metrics.gradients import compute_gradient_orthogonality
from ..metrics.representation import collect_answer_hidden_states, compute_representation_metrics, compute_targeted_drift
from ..metrics.topk import _get_key_entity_from_example, _last_key_entity_token_position
from ..utils.memory import log_memory_usage
from .data import DataMixin

logger = logging.getLogger(__name__)


class TrainingMixin:
    """Fine-tuning loops, streaming trainers and dynamic batch sizing."""

    def train_with_parquet_streaming(self) -> Dict:
        """Train directly from Parquet file without loading full dataset into memory"""
        logger.info("Training with direct Parquet streaming")
        log_memory_usage("before Parquet streaming training")

        # If create_training_datasets_from_parquet already selected concrete examples,
        # use those to ensure the exact known/unknown ratio and counts are respected
        if isinstance(self.train_dataset, list) and len(self.train_dataset) > 0:
            logger.info(f"Using pre-selected training examples: {len(self.train_dataset)} examples")

            class SelectedExamplesDataset(TorchDataset):
                def __init__(self, examples, tokenizer, train_on_statements: bool = False,
                             train_on_answer_only: bool = False, augment_answers: bool = False,
                             augment_answers_relational: bool = False):
                    self.examples = examples
                    self.tokenizer = tokenizer
                    self.train_on_statements = train_on_statements
                    self.train_on_answer_only = train_on_answer_only
                    self.augment_answers = augment_answers
                    self.augment_answers_relational = augment_answers_relational

                def __len__(self):
                    return len(self.examples)

                def __getitem__(self, idx):
                    ex = self.examples[idx]
                    question = ex['question'].strip()
                    answer = ex['answer'].strip()
                    if self.augment_answers_relational:
                        answer = DataMixin._make_relational_answer(
                            question, answer, ex.get('relation', ''))
                    elif self.augment_answers:
                        answer = f"{answer}. The answer is {answer}."

                    if self.train_on_statements:
                        text = f"{ex['statement'].strip()}\n\n"
                        tokens = self.tokenizer(text, truncation=True, padding=False,
                                                max_length=256, return_tensors="pt")
                        input_ids = tokens['input_ids'].squeeze(0)
                        attention_mask = tokens['attention_mask'].squeeze(0)
                        labels = input_ids
                    elif self.train_on_answer_only:
                        input_ids, attention_mask, labels = \
                            DataMixin._build_answer_only_labels(
                                question, answer, self.tokenizer, max_length=256
                            )
                    else:
                        text = f"Q: {question}\nA: {answer}\n\n"
                        tokens = self.tokenizer(text, truncation=True, padding=False,
                                                max_length=256, return_tensors="pt")
                        input_ids = tokens['input_ids'].squeeze(0)
                        attention_mask = tokens['attention_mask'].squeeze(0)
                        labels = input_ids

                    return {
                        'input_ids': input_ids,
                        'attention_mask': attention_mask,
                        'labels': labels,
                        'example_id': int(idx)
                    }

            selected_dataset = SelectedExamplesDataset(
                self.train_dataset, self.tokenizer,
                train_on_statements=self.train_on_statements,
                train_on_answer_only=self.train_on_answer_only,
                augment_answers=self.augment_answers,
                augment_answers_relational=self.augment_answers_relational,
            )
            # Per-step batch size: user override or cap at 32 for memory; effective = batch_size
            if self.per_step_batch_size is not None:
                user_batch_size = min(self.per_step_batch_size, self.batch_size)
                grad_accumulation = max(1, (self.batch_size + user_batch_size - 1) // user_batch_size)
            else:
                user_batch_size = min(self.batch_size, 32)
                grad_accumulation = max(1, self.batch_size // user_batch_size)
            logger.info(f"📏 Using static batch size: {user_batch_size}")
            logger.info(f"📏 Gradient accumulation: {grad_accumulation}")
            logger.info(f"📏 Effective batch size: {user_batch_size * grad_accumulation}")
            return self.train_and_monitor(selected_dataset, override_batch_size=user_batch_size,
                                          override_grad_acc=grad_accumulation)

        # Get dataset info without loading
        parquet_file = pq.ParquetFile(self.classified_dataset_path)
        total_rows = parquet_file.metadata.num_rows
        logger.info(f"Parquet file contains {total_rows} total examples")

        # Determine total training size: if training_size is None, use all rows (maintaining ratio)
        if self.training_size is None:
            total_training = total_rows
        else:
            total_training = min(total_rows, self.training_size)

        # Calculate the split based on known_ratio
        num_known = int(total_training * self.known_ratio)
        num_unknown = total_training - num_known

        logger.info(f"Training with {total_training} examples ({num_known} known, {num_unknown} unknown)")

        # Create a true streaming dataset that loads from Parquet on-demand
        logger.info("Creating true streaming dataset from Parquet...")

        class ParquetStreamingDataset(TorchDataset):
            def __init__(self, parquet_path, total_examples, known_ratio, tokenizer,
                         train_on_statements=False, train_on_answer_only=False,
                         augment_answers=False, augment_answers_relational=False):
                self.parquet_path = parquet_path
                self.total_examples = total_examples
                self.known_ratio = known_ratio
                self.tokenizer = tokenizer
                self.train_on_statements = train_on_statements
                self.train_on_answer_only = train_on_answer_only
                self.augment_answers = augment_answers
                self.augment_answers_relational = augment_answers_relational

                # Get Parquet metadata
                self.parquet_file = pq.ParquetFile(parquet_path)
                self.total_rows = self.parquet_file.metadata.num_rows
                self.num_row_groups = self.parquet_file.metadata.num_row_groups

                # Pre-compute training indices (stratified sampling)
                known_indices = list(range(0, self.total_rows // 2))
                unknown_indices = list(range(self.total_rows // 2, self.total_rows))

                num_known = int(total_examples * known_ratio)
                num_unknown = total_examples - num_known

                selected_known = random.sample(known_indices, min(num_known, len(known_indices)))
                selected_unknown = random.sample(unknown_indices, min(num_unknown, len(unknown_indices)))

                self.training_indices = selected_known + selected_unknown
                random.shuffle(self.training_indices)

                logger.info(f"Created streaming dataset with {len(self.training_indices)} indices")

                # Store the actual training data for evaluation
                self._training_data = None

            def __len__(self):
                return len(self.training_indices)

            def __getitem__(self, idx):
                # Handle batch indexing
                if isinstance(idx, list):
                    return [self.__getitem__(i) for i in idx]

                # Get the actual data index
                data_idx = self.training_indices[idx]

                # Find the correct row group and local index
                row_group_idx = 0
                remaining_idx = data_idx

                for i in range(self.num_row_groups):
                    group_size = self.parquet_file.metadata.row_group(i).num_rows
                    if remaining_idx < group_size:
                        row_group_idx = i
                        local_idx = remaining_idx
                        break
                    remaining_idx -= group_size
                else:
                    # Fallback to last row of last group
                    row_group_idx = self.num_row_groups - 1
                    local_idx = self.parquet_file.metadata.row_group(row_group_idx).num_rows - 1

                # Load single row from Parquet
                batch_df = self.parquet_file.read_row_group(row_group_idx).to_pandas()
                example = batch_df.iloc[local_idx].to_dict()

                # Format and tokenize on-demand - FIXED: Match training format
                question = example['question'].strip()
                answer = example['answer'].strip()
                if self.augment_answers_relational:
                    answer = DataMixin._make_relational_answer(
                        question, answer, example.get('relation', ''))
                elif self.augment_answers:
                    answer = f"{answer}. The answer is {answer}."

                if self.train_on_statements:
                    text = f"{example['statement'].strip()}\n\n"
                    tokens = self.tokenizer(text, truncation=True, padding=True,
                                            max_length=256, return_tensors="pt")
                    input_ids = tokens['input_ids'].squeeze(0)
                    attention_mask = tokens['attention_mask'].squeeze(0)
                    labels = input_ids
                elif self.train_on_answer_only:
                    input_ids, attention_mask, labels = \
                        DataMixin._build_answer_only_labels(
                            question, answer, self.tokenizer, max_length=256
                        )
                else:
                    text = f"Q: {question}\nA: {answer}\n\n"
                    tokens = self.tokenizer(text, truncation=True, padding=True,
                                            max_length=256, return_tensors="pt")
                    input_ids = tokens['input_ids'].squeeze(0)
                    attention_mask = tokens['attention_mask'].squeeze(0)
                    labels = input_ids

                return {
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
                    'labels': labels,
                    'example_id': int(idx)
                }

            def get_training_data(self):
                """Get the actual training data for evaluation"""
                if self._training_data is None:
                    # Load all training data
                    known_data = []
                    unknown_data = []

                    num_known = int(self.total_examples * self.known_ratio)

                    for i, data_idx in enumerate(self.training_indices):
                        # Find the correct row group and local index
                        row_group_idx = 0
                        remaining_idx = data_idx

                        for j in range(self.num_row_groups):
                            group_size = self.parquet_file.metadata.row_group(j).num_rows
                            if remaining_idx < group_size:
                                row_group_idx = j
                                local_idx = remaining_idx
                                break
                            remaining_idx -= group_size
                        else:
                            row_group_idx = self.num_row_groups - 1
                            local_idx = self.parquet_file.metadata.row_group(row_group_idx).num_rows - 1

                        # Load single row from Parquet
                        batch_df = self.parquet_file.read_row_group(row_group_idx).to_pandas()
                        example = batch_df.iloc[local_idx].to_dict()

                        # Categorize based on index
                        if i < num_known:
                            known_data.append(example)
                        else:
                            unknown_data.append(example)

                    self._training_data = {
                        'known': known_data,
                        'unknown': unknown_data
                    }

                return self._training_data

        # Create the streaming dataset
        streaming_dataset = ParquetStreamingDataset(
            self.classified_dataset_path,
            total_training,
            self.known_ratio,
            self.tokenizer,
            train_on_statements=self.train_on_statements,
            train_on_answer_only=self.train_on_answer_only,
            augment_answers=self.augment_answers,
            augment_answers_relational=self.augment_answers_relational,
        )

        # FIXED: Store the actual training data for evaluation
        # This ensures we evaluate on the same data that was trained on
        self.actual_training_data = streaming_dataset.get_training_data()
        logger.info(
            f"Stored actual training data: {len(self.actual_training_data['known'])} known, {len(self.actual_training_data['unknown'])} unknown")

        # Train using dynamic or static batch size based on user preference
        if hasattr(self, 'use_dynamic_batch_size') and self.use_dynamic_batch_size:
            logger.info(f"🎯 Target effective batch size: {self.batch_size}")
            logger.info("🚀 Using dynamic batch size adjustment")
            results = self.train_with_dynamic_batch_size(streaming_dataset)

            # Run TriviaQA validation if requested (only if not running every epoch)
            if self.validate_triviaqa and not self.triviaqa_every_epoch:
                logger.info("Running TriviaQA validation...")
                triviaqa_results = self.evaluate_triviaqa()
                results.update(triviaqa_results)
                if self.use_wandb and "error" not in triviaqa_results:
                    self._log_triviaqa_to_wandb(triviaqa_results, step=self.epochs - 1)
            return results
        else:
            # Per-step batch size: user override (--per_step_batch_size) or cap at 32 for memory; effective = batch_size
            if self.per_step_batch_size is not None:
                user_batch_size = min(self.per_step_batch_size, self.batch_size)
                grad_accumulation = max(1, (self.batch_size + user_batch_size - 1) // user_batch_size)
            else:
                user_batch_size = min(self.batch_size, 32)
                grad_accumulation = max(1, self.batch_size // user_batch_size)
            logger.info(f"📏 Using static batch size: {user_batch_size}")
            logger.info(f"📏 Gradient accumulation: {grad_accumulation}")
            logger.info(f"📏 Effective batch size: {user_batch_size * grad_accumulation}")
            results = self.train_and_monitor(streaming_dataset, override_batch_size=user_batch_size,
                                             override_grad_acc=grad_accumulation)

            # Run TriviaQA validation if requested (only if not running every epoch)
            if self.validate_triviaqa and not self.triviaqa_every_epoch:
                logger.info("Running TriviaQA validation...")
                triviaqa_results = self.evaluate_triviaqa()
                results.update(triviaqa_results)
                if self.use_wandb and "error" not in triviaqa_results:
                    self._log_triviaqa_to_wandb(triviaqa_results, step=self.epochs - 1)
            return results

    def train_and_monitor_with_fallback(self, train_data: List[Dict]) -> Dict:
        """Train model with automatic fallback on OOM"""
        # Use self.training_size when set, else derive from the actual train_data length so
        # downstream attempts don't crash on None (e.g. Alpaca/TriviaQA-only modes).
        effective_size = self.training_size if self.training_size is not None else len(train_data)
        attempts = [
            {"batch_size": 1, "grad_acc": max(4, self.batch_size), "description": "Conservative", "data_limit": None},
            {"batch_size": 1, "grad_acc": 2, "description": "Minimal", "data_limit": effective_size},
            # FIXED: Use training size
            {"batch_size": 1, "grad_acc": 1, "description": "Ultra-minimal", "data_limit": effective_size // 2},
            # FIXED: Use half training size
        ]

        for i, attempt in enumerate(attempts):
            try:
                logger.info(f"Training attempt {i + 1}/3: {attempt['description']} settings")
                logger.info(f"  Batch size: {attempt['batch_size']}, Grad accumulation: {attempt['grad_acc']}")

                # Apply data limit if specified
                training_data = train_data
                if attempt['data_limit'] and len(train_data) > attempt['data_limit']:
                    logger.info(f"  Limiting data to {attempt['data_limit']} examples (from {len(train_data)})")
                    training_data = random.sample(train_data, attempt['data_limit'])

                log_memory_usage(f"before training attempt {i + 1}")
                return self.train_and_monitor(training_data, attempt['batch_size'], attempt['grad_acc'])
            except RuntimeError as e:
                if "out of memory" in str(e).lower() or "oom" in str(e).lower():
                    logger.warning(f"OOM error in attempt {i + 1}: {str(e)}")
                    # Clear cache aggressively
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    log_memory_usage(f"after clearing cache (attempt {i + 1})")

                    if i < len(attempts) - 1:
                        logger.info(f"Retrying with more conservative settings...")
                        continue
                    else:
                        logger.error("All training attempts failed. Consider using a smaller model.")
                        raise
                else:
                    # Not an OOM error, re-raise
                    raise

        raise RuntimeError("All training attempts failed")

    def train_and_monitor(self, train_data, override_batch_size: int = None, override_grad_acc: int = None) -> Dict:
        """Train model with FIXED parameters and NCCL timeout handling"""
        print(f"\nTraining for {self.epochs} epochs...")

        # Skip distributed initialization for single-GPU runs
        # Only initialize if we're actually in a multi-process environment
        if (
                torch.cuda.is_available()
                and hasattr(self, 'accelerator')
                and getattr(self.accelerator, 'num_processes', 1) > 1
                and os.environ.get('RANK') is not None
                and os.environ.get('WORLD_SIZE') is not None
        ):
            try:
                if (
                        hasattr(torch, 'distributed')
                        and hasattr(torch.distributed, 'is_initialized')
                        and not torch.distributed.is_initialized()
                ):
                    torch.distributed.init_process_group(
                        backend='nccl', timeout=datetime.timedelta(minutes=30)
                    )
                    logger.info("Initialized torch.distributed for multi-GPU training")
            except Exception as dist_init_err:
                logger.warning(f"Failed to initialize torch.distributed: {dist_init_err}")
                logger.info("Continuing with single-GPU mode")
        else:
            logger.info("Single-GPU mode: skipping torch.distributed initialization")

        # Check if train_data is already a dataset or needs preparation
        if hasattr(train_data, '__getitem__') and hasattr(train_data, '__len__'):
            # It's already a dataset (like our streaming dataset)
            logger.info("Using provided dataset directly")
            train_dataset = train_data
        elif isinstance(self.classified_dataset_path, str) and self.classified_dataset_path.endswith('.parquet'):
            logger.info("Using streaming dataset from Parquet file")
            train_dataset = self.create_streaming_dataset(train_data)
        else:
            logger.info("Using traditional dataset preparation")
            train_dataset = self.prepare_dataset_for_training(train_data)

        # Store the full dataset and prepare known-only dataset if needed for self-distillation
        self._full_train_dataset = train_dataset
        if (self.use_self_distill and
                self.self_distill_train_known_only_until_snapshot and
                self.self_distill_snapshot_epoch is not None and
                hasattr(self, 'actual_training_data') and
                self.actual_training_data.get('known')):
            # Create known-only dataset from known examples
            known_only_data = self.actual_training_data['known']
            self._known_only_dataset = self.prepare_dataset_for_training(known_only_data)
            if self.accelerator.is_main_process:
                logger.info(f"📚 Prepared known-only dataset for self-distillation: {len(known_only_data)} examples")
                logger.info(
                    f"📚 Will train on known-only until epoch {self.self_distill_snapshot_epoch}, then switch to full dataset")
        else:
            self._known_only_dataset = None

        # Use override parameters if provided
        batch_size = override_batch_size if override_batch_size is not None else 1
        grad_accumulation = override_grad_acc if override_grad_acc is not None else max(4, self.batch_size)

        # Disable KV cache during training to reduce memory and set train mode
        try:
            if hasattr(self.model, 'config'):
                prev_use_cache = getattr(self.model.config, 'use_cache', None)
                self.model.config.use_cache = False
                logger.info("Disabled use_cache during training to reduce memory")
        except Exception as _e:
            logger.warning(f"Could not disable use_cache: {_e}")
        self.model.train()

        # Setup optimizer with fixed learning rate as specified in the paper, over trainable params only
        from torch.optim import AdamW

        trainable_parameters = [p for p in self.model.parameters() if p.requires_grad]
        if len(trainable_parameters) == 0:
            logger.warning("No trainable parameters detected for optimizer; falling back to all parameters")
            trainable_parameters = list(self.model.parameters())
        else:
            # Use corrected counting (accounts for gradient masking in expanded FFN)
            if self.expand_without_freezing or self.trainable_parameter_groups is not None:
                # When not freezing OR when using explicit parameter groups, simply count ALL parameters with requires_grad=True
                effective_trainable = sum(param.numel() for param in self.model.parameters() if param.requires_grad)
                reason = "expand_without_freezing=True" if self.expand_without_freezing else "trainable_parameter_groups override"
                logger.info(
                    f"🔍 DEBUG: Optimizer totals - ALL trainable params: {effective_trainable:,} ({reason})")
                logger.info(
                    f"Configuring optimizer over {effective_trainable:,} effective-trainable params (all parameters)")
            else:
                # When freezing, use selective counting
                effective_trainable = 0
                # QKV params
                qkv_params_opt = 0
                for name, param in self.model.named_parameters():
                    if any(x in name.lower() for x in ["q_proj", "k_proj", "v_proj"]) and param.requires_grad:
                        qkv_params_opt += param.numel()
                effective_trainable += qkv_params_opt

                # New FFN neurons
                new_ffn_params_opt = 0
                if self.ffn_expansion_mode == "hidden":
                    # Count appended slices via module introspection
                    for mod in self.model.modules():
                        if (hasattr(self, 'HiddenExpandedFFN') and isinstance(mod, self.HiddenExpandedFFN)) or (
                                type(mod).__name__ == 'HiddenExpandedFFN'):
                            d_ff_old = getattr(mod, 'original_intermediate_size', None)
                            if d_ff_old is None:
                                continue
                            # Only count if the parameter itself is trainable (respects group overrides)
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
                else:
                    for name, param in self.model.named_parameters():
                        if any(x in name.lower() for x in
                               ["gate_proj_new", "up_proj_new", "down_proj_new"]) and param.requires_grad:
                            new_ffn_params_opt += param.numel()
                effective_trainable += new_ffn_params_opt

                # Other trainable (non-QKV, non-FFN, non-base-FFN, non-new-FFN, non-embeddings, non-lm_head)
                other_trainable_opt = 0
                for name, param in self.model.named_parameters():
                    if param.requires_grad and not any(x in name.lower() for x in
                                                       ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj",
                                                        "down_proj", "base_mlp", "gate_proj_new", "up_proj_new",
                                                        "down_proj_new", "embed_tokens", "word_embeddings", "lm_head"]):
                        other_trainable_opt += param.numel()
                        if param.numel() > 1_000_000:  # Only log large parameters
                            logger.info(f"🔍 DEBUG: Optimizer other trainable: {name} = {param.numel():,}")
                effective_trainable += other_trainable_opt

                logger.info(
                    f"🔍 DEBUG: Optimizer totals - QKV: {qkv_params_opt:,}, New FFN: {new_ffn_params_opt:,}, Other: {other_trainable_opt:,}, Total: {effective_trainable:,}")
                logger.info(
                    f"Configuring optimizer over {effective_trainable:,} effective-trainable params (QKV: {qkv_params_opt:,}, new FFN: {new_ffn_params_opt:,}, other: {other_trainable_opt:,})")
            grad_bytes = effective_trainable * 4
            adam_bytes = effective_trainable * 8
            logger.info(f"~Estimated grad+Adam memory for optimizer params: {((grad_bytes + adam_bytes) / 1e9):.2f} GB")

        # Parameter groups: higher LR for new FFN params, lower for others
        param_groups = []
        new_params = []
        base_params = []
        ffn_params = []  # All trainable FFN parameters (new + base if not frozen)
        non_ffn_params = []  # Non-FFN parameters (QKV, embeddings, etc.)

        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue

            # Check if it's a new parameter
            is_new_param = getattr(p, 'is_expanded', False) or any(
                x in n for x in ["gate_proj_new", "up_proj_new", "down_proj_new"])

            # Check if it's any FFN parameter (new or base)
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

        if self.use_adam_default_lr:
            # Use Adam's default learning rate (1e-3) for all parameters
            all_params = new_params + base_params
            if len(all_params) > 0:
                param_groups.append({"params": all_params, "lr": self.learning_rate})
        elif self.higher_lr_for_trainable_ffn:
            # Give higher LR to all trainable FFN parameters (new + base if not frozen)
            if len(ffn_params) > 0:
                param_groups.append({"params": ffn_params, "lr": self.learning_rate * 5.0})
            if len(non_ffn_params) > 0:
                param_groups.append({"params": non_ffn_params, "lr": self.learning_rate})
        elif self.higher_lr_for_new_params:
            # Use different learning rates for new vs base parameters
            if len(new_params) > 0:
                param_groups.append({"params": new_params, "lr": self.learning_rate * 5.0})
            if len(base_params) > 0:
                param_groups.append({"params": base_params, "lr": self.learning_rate})
        else:
            # Use same learning rate for all parameters
            all_params = new_params + base_params
            if len(all_params) > 0:
                param_groups.append({"params": all_params, "lr": self.learning_rate})
        self.optimizer = AdamW(
            param_groups if len(param_groups) > 0 else trainable_parameters,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )

        # Prepare model, optimizer, and data with Accelerator
        self.model, self.optimizer, train_dataset = self.accelerator.prepare(
            self.model, self.optimizer, train_dataset
        )
        # L2-SP initialization moved to setup_model_and_tokenizer() to happen after FFN expansion

        # Log device information for debugging
        device = next(self.model.parameters()).device
        logger.info(f"Model is on device: {device}")
        logger.info(f"Dataset type: {type(train_dataset)}")

        # Create data loader with device-aware collate function
        from torch.utils.data import DataLoader

        def device_collate_fn(batch):
            """Custom collate function that handles padding and ensures all tensors are on the correct device"""
            device = next(self.model.parameters()).device

            # Ensure pad_token is set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Handle batch of dictionaries
            if isinstance(batch[0], dict):
                result = {}
                for key in batch[0].keys():
                    if key in ['input_ids', 'attention_mask', 'labels']:
                        # Get all tensors for this key, converting lists to tensors if needed
                        tensors = []
                        for item in batch:
                            val = item[key]
                            # Convert to tensor if it's a list or numpy array
                            if isinstance(val, (list, np.ndarray)):
                                val = torch.tensor(val, device=device)
                            elif not isinstance(val, torch.Tensor):
                                val = torch.tensor(val, device=device)
                            # Ensure tensor is on correct device
                            if not val.is_cuda and device.type == 'cuda':
                                val = val.to(device)
                            tensors.append(val)

                        # Find the maximum length
                        max_length = max(tensor.size(0) for tensor in tensors)

                        # Pad all tensors to the same length
                        padded_tensors = []
                        for tensor in tensors:
                            if tensor.size(0) < max_length:
                                # Pad input_ids with pad_token_id, labels with -100 (ignored by loss), attention_mask with 0
                                if key == 'input_ids':
                                    padding = torch.full((max_length - tensor.size(0),),
                                                         self.tokenizer.pad_token_id,
                                                         dtype=tensor.dtype, device=tensor.device)
                                elif key == 'labels':
                                    padding = torch.full((max_length - tensor.size(0),),
                                                         -100,
                                                         dtype=tensor.dtype, device=tensor.device)
                                else:  # attention_mask
                                    padding = torch.zeros(max_length - tensor.size(0),
                                                          dtype=tensor.dtype, device=tensor.device)
                                padded_tensor = torch.cat([tensor, padding])
                            else:
                                padded_tensor = tensor
                            padded_tensors.append(padded_tensor)

                        # Stack padded tensors and move to device
                        stacked = torch.stack(padded_tensors)
                        result[key] = stacked.to(device)
                    else:
                        # Keep non-tensor data as is
                        result[key] = [item[key] for item in batch]
                return result
            else:
                # Handle batch of tensors (shouldn't happen with our dataset)
                stacked = torch.stack(batch)
                return stacked.to(device)

        # Initial dataloader (will be recreated each epoch if using known-only training)
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,  # Keep 0 for compatibility
            collate_fn=device_collate_fn
        )

        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )

        # Track results for 3 groups
        epoch_results = {
            "train_known": [],  # Training accuracy on known facts
            "train_unknown": [],  # Training accuracy on unknown facts
            "val_general": [],  # Validation accuracy on general facts (different relations)
            "hallucination_scores": [],
            "dev_delta_from_best": [],  # New metric: current dev acc delta from best-so-far
            "rd": {},  # Representation drift per layer: rd[layer_idx] = list of values
            "ns": {},  # Neighborhood stability per layer: ns[layer_idx] = list of values
        }

        # Representation reference: for SFT (no self-distill) train teacher on D_Known and cache H_ref now
        self._rep_H_ref = None
        self._rep_H_ref_dict = {}
        self._rep_layer_indices = [self.rep_layer]  # default single layer until cache sets from fractions
        self._rep_teacher_ns_baseline = None
        self._rep_teacher_ns_baseline_dict = {}
        if getattr(self, '_skip_rep_metrics', False):
            if self.accelerator.is_main_process:
                logger.info("Skipping representation metrics init (_skip_rep_metrics=True)")
        elif not self.use_self_distill or self.rep_rd_ref_epoch0:
            eval_held_rep = self._get_eval_held_metrics_rep()
            if eval_held_rep:
                # Use the initial pre-trained model (before any SFT) as reference for RD/NS.
                # Training a separate bf16 reference model via _train_rep_reference_model()
                # produces NaN hidden states due to raw bf16 training instability (no AMP/fp32
                # master weights), causing rd=0 ns=0 in wandb. Using self.model directly
                # captures the pre-training baseline and avoids the NaN issue entirely.
                # When rep_rd_ref_epoch0=True in a self-distill run, this anchors RD/NS to
                # epoch 0 instead of the teacher snapshot, making it comparable to SFT runs.
                self._cache_rep_reference(self.model)

                if getattr(self, "compute_topk_similarity_metrics", False):
                    # Sample synthetic training examples for targeted drift (cap at 500).
                    synth_sample = (getattr(self, "actual_training_data", {}) or {}).get("unknown_synthetic", [])[:500]
                    self._synth_rep_sample = synth_sample
                    self._H_synth_ref_dict = {}
                    self._H_held_ref_for_td_dict = {}
                    # Fixed subsample for gradient orthogonality (same across epochs for comparability).
                    self._grad_ortho_unk_sample = (getattr(self, "actual_training_data", {}) or {}).get("unknown_synthetic", [])[:128]
                    self._grad_ortho_held_sample = (getattr(self, "_eval_held_metrics_rep", None) or [])[:128]
                    if synth_sample and getattr(self, "_eval_held_metrics_rep", None):
                        _td_device = next(self.model.parameters()).device
                        _td_unwrap = self.accelerator.unwrap_model(self.model) if hasattr(self,
                                                                                          "accelerator") else self.model
                        for layer_idx in self._rep_layer_indices:
                            self._H_held_ref_for_td_dict[layer_idx] = collect_answer_hidden_states(
                                _td_unwrap, self._eval_held_metrics_rep,
                                self.tokenizer, _td_device, layer=layer_idx,
                                batch_size=self.rep_batch_size,
                            )
                            self._H_synth_ref_dict[layer_idx] = collect_answer_hidden_states(
                                _td_unwrap, synth_sample,
                                self.tokenizer, _td_device, layer=layer_idx,
                                batch_size=self.rep_batch_size,
                            )

        elif getattr(self, "compute_grad_ortho", False):
            # Self-distill path: gradient orthogonality doesn't need the teacher snapshot —
            # initialize the fixed samples now so the metric is available from epoch 1.
            eval_held_rep = self._get_eval_held_metrics_rep()
            if eval_held_rep:
                self._grad_ortho_unk_sample = (getattr(self, "actual_training_data", {}) or {}).get("unknown_synthetic", [])[:128]
                self._grad_ortho_held_sample = eval_held_rep[:128]

        # Evaluate before training
        print(f"\n{'=' * 60}")
        print("🔍 EVALUATING BEFORE TRAINING")
        print(f"{'=' * 60}")

        eval_start_time = time.time()
        train_known_acc, train_unknown_acc, val_general_acc, val_class_accuracies, original_val_class_accuracies, original_train_known_acc, original_train_unknown_acc, original_val_general_acc, train_unknown_original_acc, train_unknown_synthetic_acc = self.evaluate_current_model()
        # Alpaca/TriviaQA-with-EQ modes: dedicated metric track (no-op when not in those modes).
        initial_external_eval = self._evaluate_external_train_subset()
        if initial_external_eval is not None:
            initial_external_train_acc, initial_external_train_name = initial_external_eval
        else:
            initial_external_train_acc, initial_external_train_name = None, None
        # Alpaca-EQ mode: multi-slice aux eval (no-op when not in that mode).
        initial_aux_eval_accs = self._evaluate_aux_subsets()
        eval_time = time.time() - eval_start_time

        hallucination_score = train_known_acc - val_general_acc
        best_dev_acc = val_general_acc  # initialize best dev accuracy

        epoch_results["train_known"].append(train_known_acc)
        epoch_results["train_unknown"].append(train_unknown_acc)
        epoch_results["val_general"].append(val_general_acc)
        epoch_results["hallucination_scores"].append(hallucination_score)
        epoch_results["dev_delta_from_best"].append(0.0)  # at epoch 0 best==current

        # Representation metrics at epoch 0 (if reference already cached)
        if getattr(self, "_rep_H_ref_dict", None) and getattr(self, "_eval_held_metrics_rep", None):
            device = next(self.model.parameters()).device
            model_unwrap = self.accelerator.unwrap_model(self.model) if hasattr(self, "accelerator") else self.model
            for layer_idx in self._rep_layer_indices:
                H_cur = collect_answer_hidden_states(
                    model_unwrap, self._eval_held_metrics_rep, self.tokenizer, device,
                    layer=layer_idx, batch_size=self.rep_batch_size,
                )
                H_ref = self._rep_H_ref_dict[layer_idx]
                rep_m = compute_representation_metrics(H_cur, H_ref, self._ns_subsample_indices)
                if layer_idx not in epoch_results["rd"]:
                    epoch_results["rd"][layer_idx] = []
                    epoch_results["ns"][layer_idx] = []
                rd_val = rep_m["rd"]
                ns_val = rep_m["ns"]
                epoch_results["rd"][layer_idx].append(rd_val if np.isfinite(rd_val) else 0.0)
                epoch_results["ns"][layer_idx].append(ns_val if np.isfinite(ns_val) else 0.0)
                # Debug: why rd/ns might be 0 at epoch 0 (e.g. H_cur == H_ref or wrong positions)
                if self.accelerator.is_main_process and layer_idx == self._rep_layer_indices[0]:
                    same = np.allclose(H_cur, H_ref, rtol=1e-5, atol=1e-6)
                    mean_norm_cur = float(np.linalg.norm(H_cur, axis=1).mean())
                    mean_norm_ref = float(np.linalg.norm(H_ref, axis=1).mean())
                    logger.info(
                        "Representation debug (epoch 0): H_cur==H_ref=%s, mean_norm cur=%.4f ref=%.4f",
                        same, mean_norm_cur, mean_norm_ref,
                    )
                    for i, ex in enumerate(self._eval_held_metrics_rep[:3]):
                        ent = _get_key_entity_from_example(ex)
                        pos = _last_key_entity_token_position(ex, self.tokenizer, 256)
                        logger.info("  example %d: entity=%r, pos=%d", i, ent or "(empty)", pos)
        else:
            for layer_idx in getattr(self, "_rep_layer_indices", [self.rep_layer]):
                if layer_idx not in epoch_results["rd"]:
                    epoch_results["rd"][layer_idx] = []
                    epoch_results["ns"][layer_idx] = []
                epoch_results["rd"][layer_idx].append(0.0)
                epoch_results["ns"][layer_idx].append(0.0)

        if self.accelerator.is_main_process and epoch_results.get("rd") and getattr(self, "_rep_layer_indices", None):
            _rd_vals = [epoch_results["rd"][i][-1] for i in self._rep_layer_indices if
                        i in epoch_results["rd"] and epoch_results["rd"][i]]
            _ns_vals = [epoch_results["ns"][i][-1] for i in self._rep_layer_indices if
                        i in epoch_results["ns"] and epoch_results["ns"][i]]
            if _rd_vals and _ns_vals:
                logger.info("Representation metrics (epoch 0): rd=%.4f ns=%.4f (mean over %d layers)",
                            np.mean(_rd_vals), np.mean(_ns_vals), len(_rd_vals))

        # TriviaQA evaluation before training (so we see baseline in log and wandb)
        initial_triviaqa_results = None
        if self.validate_triviaqa:
            logger.info("Running TriviaQA validation (pre-training baseline)...")
            initial_triviaqa_results = self.evaluate_triviaqa()
            if "error" not in initial_triviaqa_results:
                logger.info(
                    f"TriviaQA (pre-training): accuracy={initial_triviaqa_results.get('triviaqa_accuracy', 0):.3f} ({initial_triviaqa_results.get('triviaqa_correct', 0)}/{initial_triviaqa_results.get('triviaqa_total', 0)})")

        # Pre-training AlpacaEval — provides the baseline for the win-rate / preferred-rate
        # so you can see whether training drifted the model better or worse vs the same
        # reference. Default ON when --run_alpaca_eval is set; opt out with --no_initial_alpaca_eval.
        initial_alpaca_eval_results = None
        if (getattr(self, 'run_alpaca_eval', False)
                and not getattr(self, 'no_initial_alpaca_eval', False)
                and self.accelerator.is_main_process):
            logger.info("=" * 60)
            logger.info("🏆 Running PRE-TRAINING AlpacaEval (initial baseline) ...")
            logger.info("=" * 60)
            try:
                initial_alpaca_eval_results = self.evaluate_alpaca_eval()
                if "error" in initial_alpaca_eval_results:
                    logger.warning(f"Pre-training AlpacaEval skipped: {initial_alpaca_eval_results['error']}")
                    initial_alpaca_eval_results = None
                else:
                    initial_alpaca_eval_results["alpaca_eval/stage"] = "initial"
                    logger.info(
                        f"📊 Initial AlpacaEval: win_rate={initial_alpaca_eval_results.get('alpaca_eval/win_rate', 0):.4f}, "
                        f"preferred_rate={initial_alpaca_eval_results.get('alpaca_eval/preferred_rate', 0):.4f}"
                    )
            except Exception as _e:
                logger.error(f"Pre-training AlpacaEval raised: {_e}", exc_info=True)
                initial_alpaca_eval_results = None

        # Compute initial down_proj activation percentage
        initial_down_proj_activation_pct = self._compute_down_proj_activation_percentage()

        print(f"\n📊 Initial Model Performance:")
        print(f"   🎯 Train Known Accuracy: {train_known_acc:.3f}")
        print(f"   ❓ Train Unknown Accuracy: {train_unknown_acc:.3f}")
        if train_unknown_original_acc > 0 or train_unknown_synthetic_acc > 0:
            print(f"      └─ Original Unknown: {train_unknown_original_acc:.3f}")
            print(f"      └─ Synthetic Unknown: {train_unknown_synthetic_acc:.3f}")
        print(f"   🌐 Val General Accuracy: {val_general_acc:.3f}")
        if initial_external_train_acc is not None:
            print(f"   📚 {initial_external_train_name} Train Accuracy: {initial_external_train_acc:.3f}")
        for _slice_name, _acc in initial_aux_eval_accs.items():
            print(f"   📚 Aux [{_slice_name}]: {_acc:.3f}")
        if initial_triviaqa_results and "error" not in initial_triviaqa_results:
            tq_acc = initial_triviaqa_results.get("triviaqa_accuracy", 0)
            tq_correct = initial_triviaqa_results.get("triviaqa_correct", 0)
            tq_total = initial_triviaqa_results.get("triviaqa_total", 0)
            print(f"   📚 TriviaQA Accuracy: {tq_acc:.3f} ({tq_correct}/{tq_total})")
        if initial_alpaca_eval_results:
            print(f"   🏆 AlpacaEval (initial): win_rate={initial_alpaca_eval_results.get('alpaca_eval/win_rate', 0):.4f}, "
                  f"preferred_rate={initial_alpaca_eval_results.get('alpaca_eval/preferred_rate', 0):.4f}")
        print(f"   🎭 Hallucination Score: {hallucination_score:.3f}")
        print(f"   📉 Dev delta from best: {0.0:.3f}")
        print(f"   ⏱️  Evaluation Time: {eval_time:.1f}s")
        print(f"   🔍 Down_proj activation: {initial_down_proj_activation_pct:.2f}% (new neurons with non-zero weights)")

        # Log comprehensive initial performance to wandb
        if self.use_wandb:
            # Get initial GPU memory usage
            initial_memory = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
            initial_total = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0

            wandb_log_data = {
                "epoch": 0,
                "train_loss": 0.0,  # No training yet
                "train_known_accuracy": train_known_acc,
                "train_unknown_accuracy": train_unknown_acc,
                "val_general_accuracy": val_general_acc,
                "hallucination_score": hallucination_score,
                "eval_time": eval_time,
                "gpu/memory_initial_gb": initial_memory,
                "gpu/memory_total_gb": initial_total,
                "gpu/memory_utilization_initial": initial_memory / initial_total if initial_total > 0 else 0,
                # Add more detailed metrics
                "evaluation/known_accuracy": train_known_acc,
                "evaluation/unknown_accuracy": train_unknown_acc,
                "evaluation/unknown_original_accuracy": train_unknown_original_acc,
                "evaluation/unknown_synthetic_accuracy": train_unknown_synthetic_acc,
                "evaluation/general_accuracy": val_general_acc,
                "training/epoch_loss": 0.0,
                "training/epoch": 0,
                "training/learning_rate": self.learning_rate,
                "training/batch_size": self.batch_size,
                "training/effective_batch_size": self.batch_size * grad_accumulation
            }
            if initial_external_train_acc is not None:
                name_key = initial_external_train_name.lower()
                wandb_log_data[f"train_{name_key}_accuracy"] = initial_external_train_acc
                wandb_log_data[f"evaluation/{name_key}_accuracy"] = initial_external_train_acc
            for _slice_name, _acc in initial_aux_eval_accs.items():
                wandb_log_data[f"eval/{_slice_name}/accuracy"] = _acc
            # Per-knowledge-degree breakdown for each aux slice (initial / pre-training eval).
            _init_aux_per_class = getattr(self, '_last_aux_class_accuracies', {}) or {}
            for _slice_name, _per_class in _init_aux_per_class.items():
                for _cls, _cls_acc in _per_class.items():
                    wandb_log_data[f"eval/{_slice_name}/{_cls}_accuracy"] = _cls_acc
            # Pre-training AlpacaEval (epoch 0 baseline).
            if initial_alpaca_eval_results:
                wandb_log_data.update(initial_alpaca_eval_results)

            # Add per-class accuracies for validation
            for class_name, class_acc in val_class_accuracies.items():
                wandb_log_data[f"val_{class_name.lower()}_accuracy"] = class_acc

            # Add original parameters accuracies if available
            for class_name, class_acc in original_val_class_accuracies.items():
                wandb_log_data[f"val_{class_name.lower()}_accuracy_original"] = class_acc

            # Add overall original parameters metrics
            wandb_log_data["train_known_accuracy_original"] = original_train_known_acc
            wandb_log_data["train_unknown_accuracy_original"] = original_train_unknown_acc
            wandb_log_data["val_general_accuracy_original"] = original_val_general_acc

            # Add down_proj activation percentage for debugging
            down_proj_activation_pct = self._compute_down_proj_activation_percentage()
            wandb_log_data["debug/down_proj_activation_percentage"] = down_proj_activation_pct
            # Per-relation held-out accuracies (for aggregation in wandb)
            for rel, acc in getattr(self, '_last_eval_relation_accuracies', {}).items():
                wandb_log_data[f"eval/relation/{rel}/accuracy"] = acc
                wandb_log_data[f"eval/relation/{rel}/count"] = getattr(self, '_last_eval_relation_counts', {}).get(rel,
                                                                                                                   0)
            # Top-k similarity metrics (teacher top-k on HighlyKnown held vs current top-k on Unknown)
            # NTR & Spearman = set/rank similarity; JSD = distribution divergence (can trend opposite).
            topk_metrics = getattr(self, '_last_topk_similarity_metrics', None)
            if topk_metrics:
                wandb_log_data["topk_similarity/ntr"] = topk_metrics["ntr"]
                wandb_log_data["topk_similarity/spearman"] = topk_metrics["spearman"]
                wandb_log_data["topk_similarity/rank_rho"] = topk_metrics[
                    "spearman"]  # same as spearman (Rank-ρ in plots)
                wandb_log_data["topk_similarity/jsd"] = topk_metrics["jsd"]
            # Representation drift and neighborhood stability — run-type-agnostic keys, per layer + mean
            if getattr(self, "_rep_H_ref_dict", None) and len(epoch_results.get("rd", {})) > 0:
                layer_indices = getattr(self, "_rep_layer_indices", [self.rep_layer])
                rd_vals = [epoch_results["rd"][i][-1] for i in layer_indices if
                           i in epoch_results["rd"] and len(epoch_results["rd"][i]) > 0]
                ns_vals = [epoch_results["ns"][i][-1] for i in layer_indices if
                           i in epoch_results["ns"] and len(epoch_results["ns"][i]) > 0]
                for i, layer_idx in enumerate(layer_indices):
                    lbl = f"L{layer_idx}"
                    if layer_idx in epoch_results["rd"] and epoch_results["rd"][layer_idx]:
                        wandb_log_data[f"rep/{lbl}/rd"] = epoch_results["rd"][layer_idx][-1]
                    if layer_idx in epoch_results["ns"] and epoch_results["ns"][layer_idx]:
                        wandb_log_data[f"rep/{lbl}/ns"] = epoch_results["ns"][layer_idx][-1]
                if rd_vals:
                    wandb_log_data["rep/rd"] = sum(rd_vals) / len(rd_vals)
                if ns_vals:
                    wandb_log_data["rep/ns"] = sum(ns_vals) / len(ns_vals)
            # Include TriviaQA pre-training in same log so wandb step stays consistent (avoids "step 0 < current step" warning)
            if initial_triviaqa_results and "error" not in initial_triviaqa_results:
                wandb_log_data["eval/triviaqa/accuracy"] = initial_triviaqa_results.get("triviaqa_accuracy", 0)
                wandb_log_data["eval/triviaqa/correct"] = initial_triviaqa_results.get("triviaqa_correct", 0)
                wandb_log_data["eval/triviaqa/total"] = initial_triviaqa_results.get("triviaqa_total", 0)
                wandb_log_data["eval/triviaqa/eval_size"] = initial_triviaqa_results.get("triviaqa_eval_size", 0)
            wandb.log(wandb_log_data)

        # Custom training loop with Accelerator and comprehensive logging
        total_start_time = time.time()

        # Log training configuration once before the epoch loop
        logger.info("=== Training Configuration ===")
        logger.info(f"  train_on_answer_only : {self.train_on_answer_only}")
        logger.info(f"  train_on_statements  : {self.train_on_statements}")
        logger.info(f"  augment_answers      : {self.augment_answers}")
        logger.info(f"  augment_answers_relational: {self.augment_answers_relational}")
        logger.info(f"  grad_amp_factor      : {self.grad_amp_factor}")
        logger.info(f"  learning_rate        : {self.learning_rate}")
        logger.info(f"  epochs               : {self.epochs}")
        logger.info(f"  batch_size (effective): {self.batch_size}")
        logger.info("===============================")

        # Handle immediate freezing (freeze_non_new_after_epochs=0)
        if (self.freeze_non_new_after_epochs is not None
                and not self._did_freeze_non_new
                and int(self.freeze_non_new_after_epochs) == 0):
            self._freeze_non_new_and_rebuild_optimizer()
            self._did_freeze_non_new = True

        for epoch in range(self.epochs):
            epoch_start_time = time.time()

            # Switch to known-only dataset if training known-only until snapshot epoch
            current_epoch_num = epoch + 1  # 1-based epoch number
            use_known_only = (self.use_self_distill and
                              self.self_distill_train_known_only_until_snapshot and
                              self.self_distill_snapshot_epoch is not None and
                              current_epoch_num <= self.self_distill_snapshot_epoch and
                              hasattr(self, '_known_only_dataset') and
                              self._known_only_dataset is not None)

            if use_known_only:
                epoch_dataset = self._known_only_dataset
                if self.accelerator.is_main_process:
                    logger.info(
                        f"📚 Epoch {current_epoch_num}: Training on KNOWN-ONLY examples (until snapshot at epoch {self.self_distill_snapshot_epoch})")
            else:
                epoch_dataset = self._full_train_dataset
                if (self.use_self_distill and
                        self.self_distill_train_known_only_until_snapshot and
                        self.self_distill_snapshot_epoch is not None and
                        current_epoch_num == self.self_distill_snapshot_epoch + 1):
                    if self.accelerator.is_main_process:
                        logger.info(
                            f"📚 Epoch {current_epoch_num}: Switching to FULL dataset (known + unknown) after snapshot")

            # Recreate dataloader with appropriate dataset for this epoch
            train_dataloader = DataLoader(
                epoch_dataset,
                batch_size=batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=0,  # Keep 0 for compatibility
                collate_fn=device_collate_fn
            )

            if self.accelerator.is_main_process:
                print(f"\n{'=' * 60}")
                print(f"🚀 EPOCH {epoch + 1}/{self.epochs}")
                print(f"{'=' * 60}")
                log_memory_usage(f"before epoch {epoch + 1}")
                # Early L2-SP visibility: compute once at epoch start
                if self.use_l2sp:
                    try:
                        l2sp_probe = self._compute_l2sp_loss()
                        logger.info(
                            f"🔒 L2-SP Loss (epoch-start probe): {float(l2sp_probe):.6f} | snapshot_params={len(self.l2sp_params)}")
                    except Exception as _e:
                        logger.warning(f"L2-SP probe failed: {_e}")

            # Training loop with progress bar
            self.model.train()
            total_loss = 0
            num_batches = 0

            # Calculate total steps for progress bar
            total_steps = len(train_dataloader)
            effective_steps = math.ceil(total_steps / grad_accumulation) if total_steps > 0 else 0

            if self.accelerator.is_main_process:
                print(f"📊 Training: {total_steps} batches, {effective_steps} effective steps")
                print(f"⚙️  Batch size: {batch_size}, Gradient accumulation: {grad_accumulation}")

                # Create minimal progress bar (less verbose)
                pbar = tqdm(
                    total=total_steps,
                    desc=f"Epoch {epoch + 1}/{self.epochs}",
                    unit="batch",
                    ncols=60,  # Reduced width
                    position=0,
                    leave=True,
                    disable=self.quiet_logging  # Disable progress bar if quiet logging
                )

            batch_times = []
            loss_history = []

            for batch_idx, batch in enumerate(train_dataloader):
                batch_start_time = time.time()

                # Forward pass
                outputs = self.model(**batch)
                loss = outputs.loss

                # Accumulate MAS importance (before backward pass)
                if self.use_mas:
                    self._accumulate_mas_importance(outputs)

                # Add mitigation strategy losses
                if self.use_ewc:
                    ewc_loss = self._compute_ewc_loss()
                    loss = loss + ewc_loss
                    if self.accelerator.is_main_process and batch_idx % 100 == 0:
                        logger.info(f"🔒 EWC Loss: {ewc_loss.item():.6f}")
                # Add L2-SP loss
                if self.use_l2sp:
                    l2sp_loss = self._compute_l2sp_loss()
                    loss = loss + l2sp_loss
                    if self.accelerator.is_main_process and (batch_idx == 0 or batch_idx % 100 == 0):
                        logger.info(f"🔒 L2-SP Loss: {float(l2sp_loss):.6f}")

                if self.use_behavior_regularization:
                    behavior_reg_loss = self._compute_behavior_regularization_loss(
                        batch['input_ids'],
                        batch.get('attention_mask', None)
                    )
                    loss = loss + behavior_reg_loss
                    if self.accelerator.is_main_process and batch_idx % 100 == 0:
                        logger.info(f"🔒 Behavior Reg Loss: {behavior_reg_loss.item():.6f}")

                # Add group sparsity regularization loss for dynamic neuron pruning
                if self.use_group_sparsity_pruning:
                    group_sparsity_loss = self._compute_group_sparsity_loss()
                    loss = loss + group_sparsity_loss
                    if self.accelerator.is_main_process and batch_idx % 100 == 0:
                        logger.info(f"🌿 Group Sparsity Loss: {group_sparsity_loss.item():.6f}")

                # Add MAS loss
                if self.use_mas:
                    mas_loss = self._compute_mas_loss()
                    loss = loss + mas_loss
                    if self.accelerator.is_main_process and batch_idx % 100 == 0:
                        logger.info(f"🧠 MAS Loss: {mas_loss.item():.6f}")

                # Add orthogonal regularization loss
                if self.use_orthogonal_regularization:
                    orthogonal_loss = self._compute_orthogonal_regularization_loss()
                    loss = loss + orthogonal_loss
                    if self.accelerator.is_main_process and batch_idx % 100 == 0:
                        logger.info(f"⟂ Orthogonal Reg Loss: {orthogonal_loss.item():.6f}")

                # Self-distillation: add KL loss if teacher exists (snapshot taken end of snapshot epoch)
                # Self-distillation active only AFTER snapshot is taken
                if self.use_self_distill and (self.self_distill_lambda > 0.0) and getattr(self,
                                                                                          '_self_distill_snapshot_done',
                                                                                          False):
                    # ── One-time log of distillation mode ────────────────────────────
                    if not self._self_distill_active_logged and self.accelerator.is_main_process:
                        vocab_size = getattr(getattr(self.model, 'config', None), 'vocab_size', None)
                        if self.self_distill_cache_topk > 0.0:
                            K_log = self._resolve_topk_count(vocab_size) if vocab_size else '?'
                            if vocab_size and isinstance(K_log, int) and K_log >= vocab_size:
                                pct_str = f"100% — full vocab, dense path"
                            elif vocab_size:
                                pct_str = f"{self.self_distill_cache_topk * 100:.1f}% of vocab = {K_log} tokens"
                            else:
                                pct_str = f"frac={self.self_distill_cache_topk}"
                            if self.self_distill_cache_logits and self.self_distill_cache_dir:
                                mode_str = "disk cache"
                            elif self.self_distill_cache_logits:
                                mode_str = "in-memory cache"
                            else:
                                mode_str = "live inference (on-the-fly topk, no pre-caching)"
                            logger.info(f"🎓 Self-distillation ACTIVE: top-k mode — {pct_str}, {mode_str}")
                        else:
                            logger.info(f"🎓 Self-distillation ACTIVE: full logits — live teacher inference")
                        self._self_distill_active_logged = True

                    teacher_logits = None
                    if self.self_distill_cache_logits:
                        # ── Cache / top-k path ────────────────────────────────────────────────
                        # ── Extract batch IDs (needed for cache lookup and lazy population) ──
                        ids = batch.get('example_id') or batch.get('ids')
                        ids_list = ids.detach().cpu().tolist() if isinstance(ids, torch.Tensor) else (
                            list(ids) if ids is not None else None)
                        # ── Guard: error only when both cache AND teacher are unavailable ──────
                        # topk >= 1.0 means full-vocab dense path — nothing is ever cached, so an
                        # empty cache is expected; teacher stays alive for the whole run.
                        if (self.self_distill_cache_topk > 0.0
                                and self.self_distill_cache_topk < 1.0  # sparse path only
                                and len(self._self_distill_cache) == 0
                                and getattr(self, '_self_distill_teacher', None) is None):
                            raise RuntimeError(
                                f"[Self-distill] top-k cache is empty (topk={self.self_distill_cache_topk}) and "
                                "no teacher model is available — cannot compute KL loss."
                            )
                        # ── Try cache first (works even after teacher model has been freed) ──
                        if len(self._self_distill_cache) > 0:
                            if ids_list is not None:
                                gathered = []
                                if self._self_distill_cache.get(
                                        '__disk__') and self._self_distill_id_to_row is not None:
                                    for ex_id in ids_list:
                                        row = self._self_distill_id_to_row.get(ex_id)
                                        if row is None:
                                            gathered = []
                                            break
                                        ind = torch.from_numpy(self._self_distill_indices_mm[row].copy()).long()
                                        val = torch.from_numpy(self._self_distill_values_mm[row].copy()).float()
                                        gathered.append({'indices': ind, 'values': val})
                                else:
                                    for ex_id in ids_list:
                                        entry = self._self_distill_cache.get(ex_id)
                                        if entry is None:
                                            gathered = []
                                            break
                                        if 'logits' in entry:
                                            gathered.append(entry['logits'])
                                        else:
                                            gathered.append({'indices': entry['indices'], 'values': entry['values']})
                                if len(gathered) == len(ids_list):
                                    teacher_logits = gathered
                            # ── On lookup failure: disk always errors; in-memory may have gaps ──
                            if teacher_logits is None and self.self_distill_cache_topk > 0.0:
                                if self.self_distill_cache_dir:  # disk: always error on miss
                                    cache_size = len(
                                        self._self_distill_id_to_row) if self._self_distill_id_to_row is not None else len(
                                        self._self_distill_cache)
                                    raise RuntimeError(
                                        f"[Self-distill] top-k cache lookup failed (topk={self.self_distill_cache_topk}). "
                                        f"batch has ids: {ids_list is not None}. "
                                        f"cache entries: {cache_size}. "
                                        f"This means the batch contains example IDs not present in the snapshot cache. "
                                        f"Ensure example_id/ids fields are in the dataloader and match those seen at snapshot epoch."
                                    )
                                elif getattr(self, '_self_distill_teacher', None) is None:
                                    # In-memory lazy: teacher freed but some IDs not cached (e.g. drop_last gap).
                                    # Skip KL for this batch — teacher_logits stays None.
                                    if self.accelerator.is_main_process and batch_idx % 100 == 0:
                                        missing = sum(
                                            1 for ex_id in (ids_list or []) if ex_id not in self._self_distill_cache)
                                        logger.warning(
                                            f"[Self-distill] {missing} uncached example(s) in batch — skipping KL for this batch")
                        # ── Live teacher inference (top-k or dense fallback) ─────────────────
                        if teacher_logits is None and getattr(self, '_self_distill_teacher', None) is not None:
                            if self.self_distill_teacher_on_cpu:
                                _t_batch = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                                with torch.no_grad():
                                    raw_logits = self._self_distill_teacher(**_t_batch).logits.detach()
                            else:
                                with torch.no_grad():
                                    raw_logits = self._self_distill_teacher(**batch).logits.detach()
                            V = raw_logits.size(-1)
                            K = self._resolve_topk_count(V)
                            if K <= 0 or K >= V:
                                teacher_logits = raw_logits.to(outputs.logits.device)
                            else:
                                vals, idxs = self._select_k_logits(raw_logits.float(), K)  # [B, S, K]
                                teacher_logits = (idxs, vals)  # tuple; KL block handles device transfer
                                if self.accelerator.is_main_process and batch_idx % 100 == 0:
                                    self._log_topk_coverage(raw_logits, idxs, K, V, batch)
                                # ── Lazy in-memory cache population ──────────────────────────
                                if ids_list is not None and not self.self_distill_cache_dir:
                                    for i, ex_id in enumerate(ids_list):
                                        self._self_distill_cache[ex_id] = {
                                            'indices': idxs[i].to(torch.int32).cpu(),
                                            'values': vals[i].half().cpu(),
                                        }
                    else:
                        # ── Live teacher path: no caching, teacher runs every batch ──────────
                        # topk=0.0 → disabled (no KL).
                        # topk in (0, 1) → sparse top-K; topk >= 1.0 → full logits (dense).
                        if (self.self_distill_cache_topk > 0.0
                                and getattr(self, '_self_distill_teacher', None) is not None):
                            with torch.no_grad():
                                raw_logits = self._self_distill_teacher(**batch).logits.detach()
                            V = raw_logits.size(-1)
                            K = self._resolve_topk_count(V)
                            if K >= V:
                                teacher_logits = raw_logits.to(outputs.logits.device)
                            else:
                                vals, idxs = self._select_k_logits(raw_logits.float(), K)  # [B, S, K]
                                teacher_logits = (idxs, vals)  # handled by sparse KL path
                                if self.accelerator.is_main_process and batch_idx % 100 == 0:
                                    self._log_topk_coverage(raw_logits, idxs, K, V, batch)
                    # ── Compute KL loss ───────────────────────────────────────────────
                    if teacher_logits is not None:
                        student_logits = outputs.logits
                        T = max(self.self_distill_temperature, 1e-6)
                        if isinstance(teacher_logits, (list, tuple)):
                            # Sparse top-k path — vectorised, no full-vocab softmax.
                            # Both teacher and student are renormalised over the SAME
                            # topk support, so KL is well-defined on that support.
                            B, S, V = student_logits.shape

                            if isinstance(teacher_logits, tuple):
                                # Live topk path: topk already computed on-the-fly, [B, S, K] tensors
                                ind_batch, val_batch = teacher_logits
                                ind_batch = ind_batch.to(device=student_logits.device, dtype=torch.long)
                                val_batch = val_batch.to(device=student_logits.device).float()
                            else:
                                # Cache path: examples may have been cached with different S
                                # (dynamic padding varies per batch). Trim to common length first.
                                S_common = min(e['indices'].shape[0] for e in teacher_logits)
                                ind_batch = torch.stack(
                                    [e['indices'][:S_common] for e in teacher_logits], dim=0
                                ).to(device=student_logits.device, dtype=torch.long)
                                val_batch = torch.stack(
                                    [e['values'][:S_common] for e in teacher_logits], dim=0
                                ).to(device=student_logits.device)

                            S_cache = ind_batch.shape[1]
                            use_len = min(S_cache, S)

                            # Trim both sides to use_len
                            ind_use = ind_batch[:, :use_len, :]  # [B, use_len, K]
                            val_use = val_batch[:, :use_len, :].float()  # [B, use_len, K]
                            stu_use = student_logits[:, :use_len, :]  # [B, use_len, V]

                            # Gather student logits at the topk positions
                            # → [B, use_len, K]: never materialises full-vocab softmax
                            s_logits_topk = torch.gather(
                                stu_use.float() / T, dim=-1, index=ind_use
                            )
                            # Both distributions renormalised over the shared topk support
                            s_probs = torch.softmax(s_logits_topk, dim=-1)  # [B, use_len, K]
                            t_probs = torch.softmax(val_use / T, dim=-1)  # [B, use_len, K]

                            # KL(teacher || student) on topk support [B, use_len]
                            kl_topk = (t_probs * (t_probs.clamp(min=1e-10).log()
                                                  - s_probs.clamp(min=1e-10).log())).sum(dim=-1)

                            if use_len < S:
                                # Pad remaining positions with 0; attention_mask zeros them
                                kl_full = torch.zeros(B, S, device=student_logits.device,
                                                      dtype=kl_topk.dtype)
                                kl_full[:, :use_len] = kl_topk
                                kl = kl_full.view(-1)
                            else:
                                kl = kl_topk.view(-1)
                        else:
                            # Dense path: full KL divergence
                            student_log_probs = torch.log_softmax(student_logits / T, dim=-1)
                            teacher_probs = torch.softmax(teacher_logits / T, dim=-1)
                            kl = torch.nn.functional.kl_div(
                                student_log_probs.view(-1, student_log_probs.size(-1)),
                                teacher_probs.view(-1, teacher_probs.size(-1)),
                                reduction='none'
                            ).sum(dim=-1)
                        if 'attention_mask' in batch and batch['attention_mask'] is not None:
                            mask = batch['attention_mask'].view(-1).float()
                            denom = mask.sum().clamp_min(1.0)
                            kl_loss = (kl * mask).sum() / denom
                        else:
                            kl_loss = kl.mean()
                        kl_loss = kl_loss * (T * T)
                        loss = loss + self.self_distill_lambda * kl_loss
                        if self.accelerator.is_main_process and batch_idx % 100 == 0:
                            if self.self_distill_cache_topk > 0.0 and self.self_distill_cache_topk < 1.0:
                                logger.info(
                                    f"🧪 Self-Distill KL Loss: {float(kl_loss):.6f} [topk={self.self_distill_cache_topk:.2f}]")
                            else:
                                logger.info(f"🧪 Self-Distill KL Loss: {float(kl_loss):.6f} [full logits]")

                # Backward pass (optionally amplify gradient signal)
                backward_loss = loss * self.grad_amp_factor if self.grad_amp_factor != 1.0 else loss
                self.accelerator.backward(backward_loss)

                # Gradient accumulation
                if (batch_idx + 1) % grad_accumulation == 0:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                    # Update step count and evaluate pruning if needed
                    self.pruning_stats['step_count'] += 1
                    if (self.use_group_sparsity_pruning and
                            self.pruning_stats['step_count'] - self.pruning_stats[
                                'last_pruning_eval_step'] >= self.pruning_eval_frequency):
                        self._evaluate_neuron_pruning()
                        self.pruning_stats['last_pruning_eval_step'] = self.pruning_stats['step_count']

                # Track metrics
                loss_value = loss.item()
                total_loss += loss_value
                num_batches += 1
                loss_history.append(loss_value)

                # Calculate timing
                batch_time = time.time() - batch_start_time
                batch_times.append(batch_time)

                # Update progress bar (only on main process)
                if self.accelerator.is_main_process:
                    # Calculate running averages
                    avg_loss = total_loss / num_batches
                    avg_batch_time = sum(batch_times[-100:]) / min(len(batch_times), 100)  # Last 100 batches

                    # Calculate ETA
                    remaining_batches = total_steps - batch_idx - 1
                    eta_seconds = remaining_batches * avg_batch_time
                    eta_str = time.strftime('%H:%M:%S', time.gmtime(eta_seconds))

                    # Update progress bar (less frequently)
                    if batch_idx % 10 == 0:  # Update every 10 batches instead of every batch
                        pbar.set_postfix({
                            'Loss': f'{avg_loss:.4f}',
                            'Batch': f'{batch_idx + 1}/{total_steps}',
                            'ETA': eta_str,
                            'LR': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
                        })
                    pbar.update(1)

                    # Detailed logging every 100 batches (reduced frequency)
                    if (batch_idx + 1) % 100 == 0:
                        current_memory = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
                        logger.info(f"📈 Batch {batch_idx + 1}/{total_steps} - Loss: {avg_loss:.4f}, "
                                    f"Memory: {current_memory:.1f}GB, ETA: {eta_str}")

                        # Log batch metrics to wandb (only every 100 batches)
                        if self.use_wandb:
                            wandb.log({
                                "training/batch_loss": avg_loss,
                                "training/batch": batch_idx + 1,
                                "training/epoch": epoch + 1,
                                "training/memory_gb": current_memory,
                                "training/learning_rate": self.optimizer.param_groups[0]["lr"],
                                "training/batch_time_avg": avg_batch_time,
                                "training/eta_seconds": eta_seconds,
                                "training/loss_history_std": np.std(loss_history[-100:]) if len(
                                    loss_history) > 0 else 0,
                                "training/loss_history_min": np.min(loss_history[-100:]) if len(
                                    loss_history) > 0 else 0,
                                "training/loss_history_max": np.max(loss_history[-100:]) if len(loss_history) > 0 else 0
                            })

            # Flush any remaining accumulated gradients at end of epoch
            # (happens when num_batches % grad_accumulation != 0, e.g. small datasets)
            if num_batches % grad_accumulation != 0:
                self.accelerator.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.pruning_stats['step_count'] += 1

            # Close progress bar
            if self.accelerator.is_main_process:
                pbar.close()

            # Calculate epoch statistics
            epoch_time = time.time() - epoch_start_time
            avg_epoch_loss = total_loss / num_batches if num_batches > 0 else 0

            # Take self-distillation snapshot at END of configured epoch (1-based)
            if (self.use_self_distill and (self.self_distill_lambda > 0.0)
                    and (not getattr(self, '_self_distill_snapshot_done', False))
                    and (self.self_distill_snapshot_epoch is not None)
                    and ((epoch + 1) == int(self.self_distill_snapshot_epoch))):
                try:
                    import copy
                    self._self_distill_teacher = copy.deepcopy(self.model).eval()
                    for p in self._self_distill_teacher.parameters():
                        p.requires_grad = False
                    if self.self_distill_teacher_on_cpu:
                        self._self_distill_teacher.to('cpu')
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    self._self_distill_snapshot_done = True
                    if self.accelerator.is_main_process:
                        location = "CPU" if self.self_distill_teacher_on_cpu else "GPU"
                        logger.info(
                            f"📸 Self-distillation teacher snapshot taken at end of epoch {epoch + 1} (on {location})")
                    # Cache representation reference for RD/NS on all ranks so rep metrics can be computed next epoch.
                    # Skip when rep_rd_ref_epoch0=True: reference was already set to the epoch-0 base model
                    # and should not be overwritten with the teacher snapshot.
                    eval_held_rep = self._get_eval_held_metrics_rep()
                    if eval_held_rep and not self.rep_rd_ref_epoch0:
                        self._cache_rep_reference(self._self_distill_teacher)
                        if getattr(self, "compute_topk_similarity_metrics", False):
                            synth_sample = (getattr(self, "actual_training_data", {}) or {}).get("unknown_synthetic", [])[:500]
                            self._synth_rep_sample = synth_sample
                            self._H_synth_ref_dict = {}
                            self._H_held_ref_for_td_dict = {}
                            # Fixed subsample for gradient orthogonality (same across epochs for comparability).
                            self._grad_ortho_unk_sample = (getattr(self, "actual_training_data", {}) or {}).get("unknown_synthetic", [])[:128]
                            self._grad_ortho_held_sample = (getattr(self, "_eval_held_metrics_rep", None) or [])[:128]
                            if synth_sample and getattr(self, "_eval_held_metrics_rep", None):
                                _td_device = next(self._self_distill_teacher.parameters()).device
                                _td_unwrap = self._self_distill_teacher
                                for layer_idx in self._rep_layer_indices:
                                    self._H_held_ref_for_td_dict[layer_idx] = collect_answer_hidden_states(
                                        _td_unwrap, self._eval_held_metrics_rep,
                                        self.tokenizer, _td_device, layer=layer_idx,
                                        batch_size=self.rep_batch_size,
                                    )
                                    self._H_synth_ref_dict[layer_idx] = collect_answer_hidden_states(
                                        _td_unwrap, synth_sample,
                                        self.tokenizer, _td_device, layer=layer_idx,
                                        batch_size=self.rep_batch_size,
                                    )
                except Exception as e:
                    logger.warning(f"Failed to snapshot self-distillation teacher: {e}")

            # Take L2-SP anchor snapshot at the configured epoch (deferred mode)
            if (self.use_l2sp and
                    self.l2sp_snapshot_epoch is not None and
                    not self._l2sp_snapshot_done and
                    (epoch + 1) == int(self.l2sp_snapshot_epoch)):
                if self.accelerator.is_main_process:
                    logger.info(f"📸 L2-SP: taking anchor snapshot at end of epoch {epoch + 1}")
                self._take_l2sp_snapshot(label=f"epoch {epoch + 1}")
                self._l2sp_snapshot_done = True

            # If caching is enabled and teacher exists, build/update cache on snapshot epoch end
            if (self.use_self_distill and self.self_distill_cache_logits and self._self_distill_teacher is not None
                    and (epoch + 1) == int(self.self_distill_snapshot_epoch)):
                try:
                    use_disk_cache = (
                            bool(self.self_distill_cache_dir)
                            and self.self_distill_cache_topk > 0.0
                    )
                    if use_disk_cache:
                        # ── Disk-based memmap cache ──────────────────────────────────────
                        # Avoids RAM OOM for large topk by storing the cache on disk.
                        # Always use the FULL training dataset so the cache covers all
                        # examples seen after the snapshot (known + unknown + synthetic),
                        # not just those in the current epoch's dataloader (which may be
                        # known-only when --self_distill_train_known_only_until_snapshot).
                        cache_source_dataset = getattr(self, '_full_train_dataset', None) or train_dataloader.dataset
                        cache_dl = DataLoader(
                            cache_source_dataset,
                            batch_size=batch_size,
                            shuffle=False,
                            drop_last=False,
                            num_workers=0,
                            collate_fn=device_collate_fn,
                        )
                        if self.accelerator.is_main_process:
                            logger.info(
                                f"💾 Building cache over full training dataset ({len(cache_source_dataset)} examples)")
                        # Pass 0 (no inference): collect all example IDs and seq_len.
                        os.makedirs(self.self_distill_cache_dir, exist_ok=True)
                        all_ids = []
                        seq_len_mm = None
                        for cb in cache_dl:
                            _ids = cb.get('example_id') or cb.get('ids')
                            _inp = cb.get('input_ids')
                            if _inp is not None:
                                # Track MAX seq_len across all batches (dynamic padding means batches vary)
                                seq_len_mm = max(seq_len_mm or 0, _inp.shape[1])
                            if _ids is not None:
                                _ids_list = _ids.cpu().tolist() if isinstance(_ids, torch.Tensor) else list(_ids)
                                all_ids.extend(_ids_list)
                        N_mm = len(all_ids)
                        if N_mm == 0:
                            raise RuntimeError(
                                "[Self-distill disk cache] Pass 0 collected 0 example IDs from the dataloader. "
                                "The dataset batches must include an 'example_id' or 'ids' field for disk-based "
                                "caching to work. Without IDs the cache cannot map examples to their cached logits. "
                                "Fix: add a stable integer 'example_id' column to the dataset, or switch to "
                                "in-memory caching (remove --self_distill_cache_dir)."
                            )
                        if seq_len_mm is None:
                            raise RuntimeError(
                                "[Self-distill disk cache] Pass 0 could not determine sequence length — "
                                "no 'input_ids' field found in any batch. "
                                "Fix: ensure the dataloader produces batches with an 'input_ids' key."
                            )
                        id_to_row = {ex_id: i for i, ex_id in enumerate(all_ids)}
                        # Pass 1 (with inference): fill memmaps.
                        self._self_distill_teacher.eval()
                        _first_batch_done = False
                        indices_mm = None
                        values_mm = None
                        K_mm = None
                        indices_path = os.path.join(self.self_distill_cache_dir, 'topk_indices.dat')
                        values_path = os.path.join(self.self_distill_cache_dir, 'topk_values.dat')
                        with torch.no_grad():
                            for cache_batch in cache_dl:
                                _ids = cache_batch.get('example_id') or cache_batch.get('ids')
                                if self.self_distill_teacher_on_cpu:
                                    _t_batch = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in
                                                cache_batch.items()}
                                    logits_raw = self._self_distill_teacher(**_t_batch).logits.detach()
                                else:
                                    logits_raw = self._self_distill_teacher(**cache_batch).logits.detach()
                                # Compute topk on whatever device teacher is on, then move only
                                # the small [B,S,K] result to CPU — avoids transferring full [B,S,V]
                                K_mm = self._resolve_topk_count(logits_raw.size(-1))
                                if seq_len_mm is None:
                                    seq_len_mm = logits_raw.size(1)
                                if not _first_batch_done:
                                    # Allocate memmaps now that we know (N, S, K)
                                    indices_mm = np.memmap(indices_path, dtype='int32', mode='w+',
                                                           shape=(N_mm, seq_len_mm, K_mm))
                                    values_mm = np.memmap(values_path, dtype='float16', mode='w+',
                                                          shape=(N_mm, seq_len_mm, K_mm))
                                    _first_batch_done = True
                                vals, idxs = self._select_k_logits(logits_raw.float(), K_mm)
                                del logits_raw
                                idxs_np = idxs.cpu().numpy().astype(np.int32)
                                vals_np = vals.cpu().numpy().astype(np.float16)
                                del idxs, vals
                                if _ids is not None:
                                    _ids_list = _ids.cpu().tolist() if isinstance(_ids, torch.Tensor) else list(_ids)
                                    for i, ex_id in enumerate(_ids_list):
                                        row = id_to_row.get(ex_id)
                                        if row is not None:
                                            sl = min(idxs_np.shape[1], seq_len_mm)
                                            indices_mm[row, :sl] = idxs_np[i, :sl]
                                            values_mm[row, :sl] = vals_np[i, :sl]
                        if indices_mm is not None:
                            indices_mm.flush()
                            values_mm.flush()
                        mm_shape = (N_mm, seq_len_mm, K_mm)
                        self._self_distill_id_to_row = id_to_row
                        self._self_distill_mm_shape = mm_shape
                        self._self_distill_indices_mm = np.memmap(indices_path, dtype='int32', mode='r', shape=mm_shape)
                        self._self_distill_values_mm = np.memmap(values_path, dtype='float16', mode='r', shape=mm_shape)
                        # Sentinel so the lookup branch knows this is a disk cache
                        self._self_distill_cache = {'__disk__': True}
                        if self.accelerator.is_main_process:
                            logger.info(
                                f"💾 Built disk-based self-distill logits cache: "
                                f"{N_mm} entries, seq_len={seq_len_mm}, topk={K_mm} "
                                f"→ {self.self_distill_cache_dir}"
                            )
                        # Disk cache is complete — free teacher now
                        try:
                            self._self_distill_teacher.to('cpu')
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            self._self_distill_teacher = None
                            if self.accelerator.is_main_process:
                                logger.info("🧹 Released teacher model after disk cache build")
                        except Exception:
                            pass
                    else:
                        # ── In-memory cache: lazy population ────────────────────────────
                        # No dedicated pass needed — cache is populated on-the-fly during
                        # training batches in the first post-snapshot epoch (see per-batch
                        # live inference block above). Teacher is released at end of that epoch.
                        if self.accelerator.is_main_process:
                            logger.info(
                                "💾 In-memory cache: lazy population enabled — will fill during next epoch's training batches")
                except Exception as e:
                    if self.self_distill_cache_topk > 0.0:
                        logger.error(
                            f"❌ Failed to build self-distill top-k cache (topk={self.self_distill_cache_topk}): {e}")
                        raise RuntimeError(
                            f"Self-distill top-k cache build failed — cannot continue without cache. Reason: {e}") from e
                    logger.warning(f"Failed to build self-distill cache: {e}")

            # Lazy in-memory cache: release teacher after first full post-snapshot epoch.
            # Only applies to the sparse path (topk < 1.0) — for full-vocab (topk >= 1.0)
            # nothing is cached so the teacher must stay alive for the entire run.
            if (self.use_self_distill and self.self_distill_cache_logits
                    and not self.self_distill_cache_dir  # in-memory only (disk cache freed teacher immediately)
                    and self.self_distill_cache_topk < 1.0  # sparse path only
                    and self._self_distill_snapshot_done
                    and getattr(self, '_self_distill_teacher', None) is not None
                    and self.self_distill_snapshot_epoch is not None
                    and (epoch + 1) > int(self.self_distill_snapshot_epoch)):
                try:
                    self._self_distill_teacher.to('cpu')
                    self._self_distill_teacher = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if self.accelerator.is_main_process:
                        logger.info(
                            f"🧹 Teacher released after lazy cache fill — {len(self._self_distill_cache)} entries cached")
                except Exception as e:
                    logger.warning(f"Failed to release teacher: {e}")

            # Apply FFN expansion after self-distill snapshot (once, at end of snapshot epoch)
            if (getattr(self, 'expand_ffn_after_self_distill_snapshot', False)
                    and (epoch + 1) == int(self.self_distill_snapshot_epoch)
                    and getattr(self, '_self_distill_snapshot_done', False)
                    and not getattr(self, '_expand_ffn_after_snapshot_done', False)):
                try:
                    self._expand_ffn_after_snapshot_done = True
                    if self.accelerator.is_main_process:
                        logger.info(
                            "🔧 Applying FFN expansion after self-distill snapshot (same config as expand_ffn_layers)")
                    self._expand_ffn_layers_and_selective_training()
                    self.expand_ffn_layers = True  # Mark as expanded for rest of training (orthogonal reg, etc.)
                    self._rebuild_optimizer_after_expansion()
                    if self.accelerator.is_main_process:
                        logger.info(
                            "✅ FFN expansion and optimizer rebuild complete; next epochs train on full dataset with expanded model")
                except Exception as e:
                    logger.exception(f"Failed to apply FFN expansion after snapshot: {e}")
                    self._expand_ffn_after_snapshot_done = False

            if self.accelerator.is_main_process:
                print(f"\n📊 Epoch {epoch + 1} Statistics:")
                print(f"   ⏱️  Duration: {time.strftime('%H:%M:%S', time.gmtime(epoch_time))}")
                print(f"   📉 Average Loss: {avg_epoch_loss:.4f}")
                print(f"   🧠 Batches Processed: {num_batches}")
                print(f"   ⚡ Average Batch Time: {np.mean(batch_times):.3f}s")

            # Clear cache after training
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()

            # Two-stage freeze hook (after epoch)
            if (self.freeze_non_new_after_epochs is not None
                    and not self._did_freeze_non_new
                    and epoch >= int(self.freeze_non_new_after_epochs)):
                self._freeze_non_new_and_rebuild_optimizer()
                self._did_freeze_non_new = True

            # Evaluate at end of epoch (run evaluation on all ranks; print only on main)
            if self.accelerator.is_main_process:
                logger.info("🔍 Evaluating model at end of epoch")
            eval_start_time = time.time()
            train_known_acc, train_unknown_acc, val_general_acc, val_class_accuracies, original_val_class_accuracies, original_train_known_acc, original_train_unknown_acc, original_val_general_acc, train_unknown_original_acc, train_unknown_synthetic_acc = self.evaluate_current_model()
            hallucination_score = train_known_acc - val_general_acc
            # New metric: dev accuracy drop from best so far (non-negative)
            dev_delta_from_best = max(0.0, best_dev_acc - val_general_acc)
            best_dev_acc = max(best_dev_acc, val_general_acc)

            eval_time = time.time() - eval_start_time

            epoch_results["train_known"].append(train_known_acc)
            epoch_results["train_unknown"].append(train_unknown_acc)
            epoch_results["val_general"].append(val_general_acc)
            epoch_results["hallucination_scores"].append(hallucination_score)
            epoch_results["dev_delta_from_best"].append(dev_delta_from_best)

            # Representation metrics (RD, NS) at this epoch
            if getattr(self, "_rep_H_ref_dict", None) and getattr(self, "_eval_held_metrics_rep", None):
                device = next(self.model.parameters()).device
                model_unwrap = self.accelerator.unwrap_model(self.model) if hasattr(self, "accelerator") else self.model
                try:
                    for layer_idx in self._rep_layer_indices:
                        H_cur = collect_answer_hidden_states(
                            model_unwrap, self._eval_held_metrics_rep, self.tokenizer, device,
                            layer=layer_idx, batch_size=self.rep_batch_size,
                        )
                        rep_m = compute_representation_metrics(H_cur, self._rep_H_ref_dict[layer_idx],
                                                               self._ns_subsample_indices)
                        if layer_idx not in epoch_results["rd"]:
                            epoch_results["rd"][layer_idx] = []
                            epoch_results["ns"][layer_idx] = []
                        rd_val = rep_m["rd"]
                        ns_val = rep_m["ns"]
                        epoch_results["rd"][layer_idx].append(rd_val if np.isfinite(rd_val) else 0.0)
                        epoch_results["ns"][layer_idx].append(ns_val if np.isfinite(ns_val) else 0.0)
                except Exception as e:
                    logger.warning("Representation metrics failed: %s", e, exc_info=True)
                    for layer_idx in getattr(self, "_rep_layer_indices", [self.rep_layer]):
                        if layer_idx not in epoch_results["rd"]:
                            epoch_results["rd"][layer_idx] = []
                            epoch_results["ns"][layer_idx] = []
                        epoch_results["rd"][layer_idx].append(0.0)
                        epoch_results["ns"][layer_idx].append(0.0)

            if self.accelerator.is_main_process and epoch_results.get("rd") and (epoch + 1) % 10 == 0:
                _rd_vals = [epoch_results["rd"][i][-1] for i in getattr(self, "_rep_layer_indices", []) if
                            i in epoch_results.get("rd", {}) and epoch_results["rd"][i]]
                _ns_vals = [epoch_results["ns"][i][-1] for i in getattr(self, "_rep_layer_indices", []) if
                            i in epoch_results.get("ns", {}) and epoch_results["ns"][i]]
                if _rd_vals and _ns_vals:
                    logger.info("Representation metrics (epoch %d): rd=%.4f ns=%.4f", epoch + 1, np.mean(_rd_vals),
                                np.mean(_ns_vals))

            # Compute down_proj activation percentage for logging
            down_proj_activation_pct = self._compute_down_proj_activation_percentage()

            logger.info(
                f"📈 Epoch {epoch + 1} Results: TrainKnown={train_known_acc:.3f}, TrainUnknown={train_unknown_acc:.3f}, ValGeneral={val_general_acc:.3f}, HallucinationScore={hallucination_score:.3f}, DevDeltaFromBest={dev_delta_from_best:.3f}, EvalTime={eval_time:.1f}s")
            # Alpaca/TriviaQA-with-EQ modes: dedicated metric track (separate from train_known/unknown).
            external_eval_result = self._evaluate_external_train_subset()
            if external_eval_result is not None:
                external_train_acc, external_train_name = external_eval_result
                if self.accelerator.is_main_process:
                    logger.info(f"📚 Epoch {epoch + 1} {external_train_name} Train Accuracy: {external_train_acc:.3f}")
            else:
                external_train_acc, external_train_name = None, None
            # Alpaca-EQ mode: multi-slice aux eval (held_out / train_known / train_unknown, each in alpaca + eq format).
            aux_eval_accs = self._evaluate_aux_subsets()
            if aux_eval_accs and self.accelerator.is_main_process:
                for _slice_name, _acc in aux_eval_accs.items():
                    logger.info(f"📚 Epoch {epoch + 1} Aux [{_slice_name}]: {_acc:.3f}")
            logger.info(
                f"🔍 Debug: Down_proj activation percentage: {down_proj_activation_pct:.2f}% (new neurons with non-zero weights)")

            # Run TriviaQA test (every Y) and train-sample (every X) BEFORE wandb log so we can merge into one log (wandb step stays monotonic)
            triviaqa_results_n = None
            train_sample_results = None
            if (self.validate_triviaqa and not self.triviaqa_every_epoch
                    and getattr(self, 'triviaqa_eval_every_n_epochs', None) is not None
                    and (epoch + 1) % self.triviaqa_eval_every_n_epochs == 0):
                logger.info(
                    f"Running TriviaQA validation on test set (every {self.triviaqa_eval_every_n_epochs} epochs) for epoch {epoch + 1}...")
                triviaqa_results_n = self.evaluate_triviaqa()
                if "error" not in triviaqa_results_n:
                    logger.info(
                        f"TriviaQA test (epoch {epoch + 1}): accuracy={triviaqa_results_n.get('triviaqa_accuracy', 0):.3f} ({triviaqa_results_n.get('triviaqa_correct', 0)}/{triviaqa_results_n.get('triviaqa_total', 0)})")
            if (getattr(self, 'triviaqa_train_sample_eval_every_n_epochs', None) is not None
                    and (epoch + 1) % self.triviaqa_train_sample_eval_every_n_epochs == 0):
                logger.info(
                    f"Running TriviaQA train-sample eval (every {self.triviaqa_train_sample_eval_every_n_epochs} epochs) for epoch {epoch + 1}...")
                train_sample_results = self.evaluate_triviaqa_train_sample(
                    sample_size=self.triviaqa_train_sample_size,
                    seed=epoch + 1
                )

            # Optional per-epoch AlpacaEval (slow + costs API calls — use sparingly).
            alpaca_eval_results_n = None
            if (getattr(self, 'run_alpaca_eval', False)
                    and int(getattr(self, 'alpaca_eval_every_n_epochs', 0) or 0) > 0
                    and (epoch + 1) % self.alpaca_eval_every_n_epochs == 0):
                logger.info(
                    f"Running AlpacaEval (every {self.alpaca_eval_every_n_epochs} epochs) for epoch {epoch + 1}..."
                )
                alpaca_eval_results_n = self.evaluate_alpaca_eval()
                if alpaca_eval_results_n and "error" not in alpaca_eval_results_n:
                    logger.info(
                        f"📊 AlpacaEval @ epoch {epoch + 1}: "
                        f"win_rate={alpaca_eval_results_n.get('alpaca_eval/win_rate', 0):.3f}, "
                        f"preferred_rate={alpaca_eval_results_n.get('alpaca_eval/preferred_rate', 0):.3f} "
                        f"({alpaca_eval_results_n.get('alpaca_eval/wins', 0)}W/"
                        f"{alpaca_eval_results_n.get('alpaca_eval/losses', 0)}L/"
                        f"{alpaca_eval_results_n.get('alpaca_eval/ties', 0)}T)"
                    )

            # Log comprehensive epoch metrics to wandb (include TriviaQA in same log so it appears in wandb)
            if self.use_wandb:
                # Get current GPU memory usage
                current_memory = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
                max_memory = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0

                wandb_log_data = {
                    "epoch": epoch + 1,
                    "train_loss": avg_epoch_loss,
                    "train_known_accuracy": train_known_acc,
                    "train_unknown_accuracy": train_unknown_acc,
                    "val_general_accuracy": val_general_acc,
                    "hallucination_score": hallucination_score,
                    "dev_delta_from_best": dev_delta_from_best,
                    "epoch_time": epoch_time,
                    "eval_time": eval_time,
                    "avg_batch_time": np.mean(batch_times),
                    "total_batches": num_batches,
                    "gpu/memory_current_gb": current_memory,
                    "gpu/memory_max_gb": max_memory,
                    "gpu/memory_utilization": current_memory / torch.cuda.get_device_properties(
                        0).total_memory * 1e9 if torch.cuda.is_available() else 0,
                    # Add more detailed metrics
                    "evaluation/known_accuracy": train_known_acc,
                    "evaluation/unknown_accuracy": train_unknown_acc,
                    "evaluation/unknown_original_accuracy": train_unknown_original_acc,
                    "evaluation/unknown_synthetic_accuracy": train_unknown_synthetic_acc,
                    "evaluation/general_accuracy": val_general_acc,
                    "training/epoch_loss": avg_epoch_loss,
                    "training/epoch": epoch + 1,
                    "training/loss_std": np.std(loss_history) if len(loss_history) > 0 else 0,
                    "training/loss_min": np.min(loss_history) if len(loss_history) > 0 else 0,
                    "training/loss_max": np.max(loss_history) if len(loss_history) > 0 else 0,
                    "training/learning_rate": self.optimizer.param_groups[0]["lr"]
                }
                if external_train_acc is not None:
                    name_key = external_train_name.lower()
                    wandb_log_data[f"train_{name_key}_accuracy"] = external_train_acc
                    wandb_log_data[f"evaluation/{name_key}_accuracy"] = external_train_acc
                for _slice_name, _acc in aux_eval_accs.items():
                    wandb_log_data[f"eval/{_slice_name}/accuracy"] = _acc
                # Per-knowledge-degree breakdown for each aux slice (HighlyKnown / MaybeKnown / ...).
                _aux_per_class = getattr(self, '_last_aux_class_accuracies', {}) or {}
                for _slice_name, _per_class in _aux_per_class.items():
                    for _cls, _cls_acc in _per_class.items():
                        wandb_log_data[f"eval/{_slice_name}/{_cls}_accuracy"] = _cls_acc
                # AlpacaEval if it ran this epoch.
                if alpaca_eval_results_n and "error" not in alpaca_eval_results_n:
                    wandb_log_data.update(alpaca_eval_results_n)
                    wandb_log_data["alpaca_eval/stage"] = "per_epoch"

                # Add per-class accuracies for validation
                for class_name, class_acc in val_class_accuracies.items():
                    wandb_log_data[f"val_{class_name.lower()}_accuracy"] = class_acc

                # Add original parameters accuracies if available
                for class_name, class_acc in original_val_class_accuracies.items():
                    wandb_log_data[f"val_{class_name.lower()}_accuracy_original"] = class_acc

                # Add overall original parameters metrics
                wandb_log_data["train_known_accuracy_original"] = original_train_known_acc
                wandb_log_data["train_unknown_accuracy_original"] = original_train_unknown_acc
                wandb_log_data["val_general_accuracy_original"] = original_val_general_acc

                # Add down_proj activation percentage for debugging
                down_proj_activation_pct = self._compute_down_proj_activation_percentage()
                wandb_log_data["debug/down_proj_activation_percentage"] = down_proj_activation_pct
                # Per-relation held-out accuracies (for aggregation in wandb)
                for rel, acc in getattr(self, '_last_eval_relation_accuracies', {}).items():
                    wandb_log_data[f"eval/relation/{rel}/accuracy"] = acc
                    wandb_log_data[f"eval/relation/{rel}/count"] = getattr(self, '_last_eval_relation_counts', {}).get(
                        rel, 0)

                # Top-k similarity metrics (teacher top-k on HighlyKnown held vs current top-k on Unknown)
                # NTR & Spearman = set overlap + rank agreement (higher Spearman, lower NTR = more similar).
                # JSD = distribution divergence over those k tokens (higher = more different softmax shape); can move opposite to NTR/Spearman.
                topk_metrics = getattr(self, '_last_topk_similarity_metrics', None)
                if topk_metrics:
                    wandb_log_data["topk_similarity/ntr"] = topk_metrics["ntr"]
                    wandb_log_data["topk_similarity/spearman"] = topk_metrics["spearman"]
                    wandb_log_data["topk_similarity/rank_rho"] = topk_metrics[
                        "spearman"]  # same as spearman (Rank-ρ in plots)
                    wandb_log_data["topk_similarity/jsd"] = topk_metrics["jsd"]
                # Representation drift and neighborhood stability — run-type-agnostic keys, per layer + mean
                if getattr(self, "_rep_H_ref_dict", None) and len(epoch_results.get("rd", {})) > 0:
                    layer_indices = getattr(self, "_rep_layer_indices", [self.rep_layer])
                    rd_vals = [epoch_results["rd"][i][-1] for i in layer_indices if
                               i in epoch_results["rd"] and len(epoch_results["rd"][i]) > 0]
                    ns_vals = [epoch_results["ns"][i][-1] for i in layer_indices if
                               i in epoch_results["ns"] and len(epoch_results["ns"][i]) > 0]
                    for layer_idx in layer_indices:
                        lbl = f"L{layer_idx}"
                        if layer_idx in epoch_results["rd"] and epoch_results["rd"][layer_idx]:
                            wandb_log_data[f"rep/{lbl}/rd"] = epoch_results["rd"][layer_idx][-1]
                        if layer_idx in epoch_results["ns"] and epoch_results["ns"][layer_idx]:
                            wandb_log_data[f"rep/{lbl}/ns"] = epoch_results["ns"][layer_idx][-1]
                    if rd_vals:
                        wandb_log_data["rep/rd"] = sum(rd_vals) / len(rd_vals)
                    if ns_vals:
                        wandb_log_data["rep/ns"] = sum(ns_vals) / len(ns_vals)

                # Targeted drift metrics (MTD, WMTD, mean_weight)
                if getattr(self, "compute_topk_similarity_metrics", False):
                    if (getattr(self, "_H_held_ref_for_td_dict", None)
                            and getattr(self, "_H_synth_ref_dict", None)
                            and getattr(self, "_synth_rep_sample", None)):
                        _td_device = next(self.model.parameters()).device
                        _td_unwrap = self.accelerator.unwrap_model(self.model) if hasattr(self,
                                                                                          "accelerator") else self.model
                        mtd_vals, wmtd_vals, mw_vals = [], [], []
                        # Resolve human-readable layer labels (e.g. "L7", "L14", "L21")
                        _td_layer_labels = [f"L{li}" for li in self._rep_layer_indices]
                        for li, layer_idx in enumerate(self._rep_layer_indices):
                            H_held_cur = collect_answer_hidden_states(
                                _td_unwrap, self._eval_held_metrics_rep,
                                self.tokenizer, _td_device, layer=layer_idx,
                                batch_size=self.rep_batch_size,
                            )
                            H_synth_cur = collect_answer_hidden_states(
                                _td_unwrap, self._synth_rep_sample,
                                self.tokenizer, _td_device, layer=layer_idx,
                                batch_size=self.rep_batch_size,
                            )
                            td = compute_targeted_drift(
                                self._H_held_ref_for_td_dict[layer_idx],
                                self._H_synth_ref_dict[layer_idx],
                                H_held_cur,
                                H_synth_cur,
                            )
                            mtd_vals.append(td["mtd"])
                            wmtd_vals.append(td["wmtd"])
                            mw_vals.append(td["mean_weight"])
                            # Per-layer keys: e.g. td/L7/mtd
                            lbl = _td_layer_labels[li]
                            wandb_log_data[f"td/{lbl}/mtd"] = td["mtd"]
                            wandb_log_data[f"td/{lbl}/wmtd"] = td["wmtd"]
                            wandb_log_data[f"td/{lbl}/mean_weight"] = td["mean_weight"]
                        if mtd_vals:
                            finite_mtd = [v for v in mtd_vals if np.isfinite(v)]
                            finite_wmtd = [v for v in wmtd_vals if np.isfinite(v)]
                            finite_mw = [v for v in mw_vals if np.isfinite(v)]
                            mtd_mean = sum(finite_mtd) / len(finite_mtd) if finite_mtd else float("nan")
                            wmtd_mean = sum(finite_wmtd) / len(finite_wmtd) if finite_wmtd else float("nan")
                            mw_mean = sum(finite_mw) / len(finite_mw) if finite_mw else float("nan")
                            if self.accelerator.is_main_process:
                                logger.info(
                                    "Targeted drift (epoch %d): mtd=%.4f wmtd=%.4f mean_weight=%.4f "
                                    "(n_held=%d n_synth=%d layers=%s)",
                                    epoch + 1, mtd_mean, wmtd_mean, mw_mean,
                                    len(self._eval_held_metrics_rep), len(self._synth_rep_sample),
                                    self._rep_layer_indices,
                                )
                            # Mean across layers
                            wandb_log_data["td/mtd"] = mtd_mean
                            wandb_log_data["td/wmtd"] = wmtd_mean
                            wandb_log_data["td/mean_weight"] = mw_mean
                    else:
                        if self.accelerator.is_main_process:
                            logger.debug(
                                "Targeted drift skipped (epoch %d): _H_held_ref_for_td_dict=%s "
                                "_H_synth_ref_dict=%s _synth_rep_sample=%s",
                                epoch + 1,
                                bool(getattr(self, "_H_held_ref_for_td_dict", None)),
                                bool(getattr(self, "_H_synth_ref_dict", None)),
                                bool(getattr(self, "_synth_rep_sample", None)),
                            )

                # Gradient orthogonality between unknown and held-out gradients
                if (getattr(self, "compute_grad_ortho", False)
                        and getattr(self, "_grad_ortho_unk_sample", None)
                        and getattr(self, "_grad_ortho_held_sample", None)):
                    try:
                        _go_device = next(self.model.parameters()).device
                        _go_unwrap = self.accelerator.unwrap_model(self.model) if hasattr(self, "accelerator") else self.model
                        go = compute_gradient_orthogonality(
                            model=_go_unwrap,
                            unk_examples=self._grad_ortho_unk_sample,
                            held_examples=self._grad_ortho_held_sample,
                            tokenizer=self.tokenizer,
                            device=_go_device,
                            max_samples=128,
                            batch_size=16,
                            trainable_only=True,
                        )
                        if self.accelerator.is_main_process:
                            logger.info(
                                "Gradient orthogonality (epoch %d): cos=%.4f norm_unk=%.4f norm_held=%.4f",
                                epoch + 1, go["grad_ortho"], go["grad_norm_unk"], go["grad_norm_held"],
                            )
                        wandb_log_data["grad_ortho/cos_sim"] = go["grad_ortho"]
                        wandb_log_data["grad_ortho/norm_unk"] = go["grad_norm_unk"]
                        wandb_log_data["grad_ortho/norm_held"] = go["grad_norm_held"]
                    except Exception as _go_err:
                        if self.accelerator.is_main_process:
                            logger.warning("Gradient orthogonality failed (epoch %d): %s", epoch + 1, _go_err)

                # Run TriviaQA validation every epoch if requested and add to main metrics
                if self.validate_triviaqa and self.triviaqa_every_epoch:
                    logger.info(f"Running TriviaQA validation for epoch {epoch + 1}...")
                    triviaqa_results = self.evaluate_triviaqa()
                    wandb_log_data.update({
                        "eval/triviaqa/accuracy": triviaqa_results.get("triviaqa_accuracy", 0),
                        "eval/triviaqa/correct": triviaqa_results.get("triviaqa_correct", 0),
                        "eval/triviaqa/total": triviaqa_results.get("triviaqa_total", 0),
                        "eval/triviaqa/eval_size": triviaqa_results.get("triviaqa_eval_size", 0),
                    })
                # Include TriviaQA test (every Y) and train-sample (every X) in same log so they appear in wandb
                if triviaqa_results_n and "error" not in triviaqa_results_n:
                    wandb_log_data["eval/triviaqa/accuracy"] = triviaqa_results_n.get("triviaqa_accuracy", 0)
                    wandb_log_data["eval/triviaqa/correct"] = triviaqa_results_n.get("triviaqa_correct", 0)
                    wandb_log_data["eval/triviaqa/total"] = triviaqa_results_n.get("triviaqa_total", 0)
                    wandb_log_data["eval/triviaqa/eval_size"] = triviaqa_results_n.get("triviaqa_eval_size", 0)
                if train_sample_results and "error" not in train_sample_results:
                    wandb_log_data["eval/triviaqa_train_sample/accuracy"] = train_sample_results.get(
                        "triviaqa_train_accuracy", 0)
                    wandb_log_data["eval/triviaqa_train_sample/correct"] = train_sample_results.get(
                        "triviaqa_train_correct", 0)
                    wandb_log_data["eval/triviaqa_train_sample/total"] = train_sample_results.get(
                        "triviaqa_train_total", 0)
                    wandb_log_data["eval/triviaqa_train_sample/eval_size"] = train_sample_results.get(
                        "triviaqa_train_eval_size", 0)

                wandb.log(wandb_log_data)

            # Calculate overall ETA
            if epoch < self.epochs - 1:
                avg_epoch_time = (time.time() - total_start_time) / (epoch + 1)
                remaining_epochs = self.epochs - epoch - 1
                total_eta = remaining_epochs * avg_epoch_time
                total_eta_str = time.strftime('%H:%M:%S', time.gmtime(total_eta))
                print(f"   🕐 Overall ETA: {total_eta_str}")

            # Clear cache after evaluation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()

        # Calculate final training statistics
        total_training_time = time.time() - total_start_time

        if self.accelerator.is_main_process:
            print(f"\n{'=' * 60}")
            print("🎉 TRAINING COMPLETED!")
            print(f"{'=' * 60}")
            print(f"📊 Final Training Summary:")
            print(f"   ⏱️  Total Training Time: {time.strftime('%H:%M:%S', time.gmtime(total_training_time))}")
            print(f"   🚀 Epochs Completed: {self.epochs}")
            print(f"   📈 Final Dev delta from best: {epoch_results['dev_delta_from_best'][-1]:.3f}")
            print(f"   🎯 Final Train Known Accuracy: {epoch_results['train_known'][-1]:.3f}")
            print(f"   ❓ Final Train Unknown Accuracy: {epoch_results['train_unknown'][-1]:.3f}")
            print(f"   🌐 Final Val General Accuracy: {epoch_results['val_general'][-1]:.3f}")

            # Calculate improvement
            initial_dev_delta = epoch_results['dev_delta_from_best'][0]
            final_dev_delta = epoch_results['dev_delta_from_best'][-1]
            improvement = final_dev_delta - initial_dev_delta

            print(f"\n📈 Performance Changes:")
            print(
                f"   🎭 Dev Delta from Best Change: {initial_dev_delta:.3f} → {final_dev_delta:.3f} ({improvement:+.3f})")
            print(
                f"   🎯 Known Accuracy Change: {epoch_results['train_known'][0]:.3f} → {epoch_results['train_known'][-1]:.3f}")
            print(
                f"   ❓ Unknown Accuracy Change: {epoch_results['train_unknown'][0]:.3f} → {epoch_results['train_unknown'][-1]:.3f}")
            print(
                f"   🌐 General Accuracy Change: {epoch_results['val_general'][0]:.3f} → {epoch_results['val_general'][-1]:.3f}")

            print(f"\n💾 Results saved for plotting and analysis")

            # Log final results to wandb
            if self.use_wandb:
                wandb.log({
                    "final_dev_delta_from_best": epoch_results['dev_delta_from_best'][-1],
                    "final_train_known_accuracy": epoch_results['train_known'][-1],
                    "final_train_unknown_accuracy": epoch_results['train_unknown'][-1],
                    "final_val_general_accuracy": epoch_results['val_general'][-1],
                    "total_training_time": total_training_time,
                    "improvement_dev_delta": final_dev_delta - initial_dev_delta
                })

                # Create a summary table for key metrics
                summary_data = []
                for i in range(len(epoch_results['train_known'])):
                    summary_data.append([
                        i,  # Epoch
                        epoch_results['train_known'][i],  # Known Accuracy
                        epoch_results['train_unknown'][i],  # Unknown Accuracy
                        epoch_results['val_general'][i],  # General Accuracy
                        epoch_results['dev_delta_from_best'][i]  # Dev delta from best
                    ])

                # Log summary table
                wandb.log({
                    "training_summary": wandb.Table(
                        columns=["Epoch", "Known Accuracy", "Unknown Accuracy", "General Accuracy",
                                 "Hallucination Score"],
                        data=summary_data
                    )
                })

                # Log the full training curves
                for i in range(len(epoch_results['train_known'])):
                    wandb.log({
                        "epoch_curves/train_known": epoch_results['train_known'][i],
                        "epoch_curves/train_unknown": epoch_results['train_unknown'][i],
                        "epoch_curves/val_general": epoch_results['val_general'][i],
                        "epoch_curves/dev_delta_from_best": epoch_results['dev_delta_from_best'][i],
                        "epoch_curves/epoch": i + 1
                    })

        # Store results for plotting
        self.results = epoch_results

        # Representation drift 2-panel plot (RD and NS over epochs, one line per layer)
        rd_dict = epoch_results.get("rd", {})
        ns_dict = epoch_results.get("ns", {})
        if self.accelerator.is_main_process and rd_dict and ns_dict:
            try:
                layer_indices = sorted(rd_dict.keys())
                n_epochs = len(rd_dict[layer_indices[0]]) if layer_indices else 0
                if n_epochs == 0:
                    logger.warning(
                        "Representation metrics: no epoch data (reference may not have been cached); skipping representation_drift.png")
                else:
                    epochs_x = list(range(n_epochs))
                    colors = ["#d7191c", "#1a9641", "#2c7bb6"][: len(layer_indices)]
                    frac_labels = ["1/4", "2/4", "3/4"][: len(layer_indices)] if getattr(self, "rep_layer_fractions",
                                                                                         None) else [f"layer {idx}" for
                                                                                                     idx in
                                                                                                     layer_indices]
                    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                    # RD panel
                    axes[0].axhline(0.0, color="#888", linestyle="--", linewidth=1.0, label="Teacher (RD=0)")
                    for i, layer_idx in enumerate(layer_indices):
                        lab = frac_labels[i] if i < len(frac_labels) else f"layer {layer_idx}"
                        axes[0].plot(epochs_x, rd_dict[layer_idx], color=colors[i % len(colors)], marker="o",
                                     linewidth=1.5, label=lab)
                    axes[0].set_xlabel("Epoch")
                    axes[0].set_ylabel("Representation Drift (RD)")
                    axes[0].set_title("Representation Drift")
                    axes[0].set_xlim(0, max(0, n_epochs - 1))
                    axes[0].legend()
                    axes[0].grid(axis="y", alpha=0.3)
                    # NS panel
                    teacher_ns_raw = getattr(self, "_rep_teacher_ns_baseline_dict", {}).get(layer_indices[0],
                                                                                            0.0) if layer_indices else 0.0
                    teacher_ns_first = float(teacher_ns_raw) if np.isfinite(teacher_ns_raw) else 0.0
                    axes[1].axhline(teacher_ns_first, color="#888", linestyle="--", linewidth=1.0,
                                    label=f"Teacher (NS≈{teacher_ns_first:.3f})")
                    for i, layer_idx in enumerate(layer_indices):
                        lab = frac_labels[i] if i < len(frac_labels) else f"layer {layer_idx}"
                        axes[1].plot(epochs_x, ns_dict[layer_idx], color=colors[i % len(colors)], marker="s",
                                     linewidth=1.5, label=lab)
                    axes[1].set_xlabel("Epoch")
                    axes[1].set_ylabel("Neighborhood Stability (NS)")
                    axes[1].set_title("Neighborhood Stability")
                    axes[1].set_xlim(0, max(0, n_epochs - 1))
                    axes[1].legend()
                    axes[1].grid(axis="y", alpha=0.3)
                    plt.tight_layout()
                    rep_plot_path = self.output_dir / "representation_drift.png"
                    plt.savefig(rep_plot_path, dpi=150, bbox_inches="tight")
                    plt.close()
                    logger.info("Saved representation drift plot → %s", rep_plot_path)
                    if self.use_wandb:
                        wandb.log({"representation_drift": wandb.Image(str(rep_plot_path))})
            except Exception as e:
                logger.warning("Failed to save representation_drift.png: %s", e)

        # Clean up disk-based logit cache files now that training is done
        if self._self_distill_indices_mm is not None or self._self_distill_values_mm is not None:
            self._self_distill_indices_mm = None
            self._self_distill_values_mm = None
            if self.self_distill_cache_dir:
                for _fname in ('topk_indices.dat', 'topk_values.dat'):
                    _fpath = os.path.join(self.self_distill_cache_dir, _fname)
                    try:
                        if os.path.exists(_fpath):
                            os.remove(_fpath)
                    except Exception:
                        pass
                if self.accelerator.is_main_process:
                    logger.info(f"🗑️  Removed disk logit cache from {self.self_distill_cache_dir}")

        # End-of-training AlpacaEval (LLM-as-judge via TogetherAI).
        if getattr(self, 'run_alpaca_eval', False) and self.accelerator.is_main_process:
            logger.info("=" * 60)
            logger.info("🏆 Running end-of-training AlpacaEval ...")
            logger.info("=" * 60)
            try:
                ae = self.evaluate_alpaca_eval()
                if "error" not in ae:
                    epoch_results.setdefault("alpaca_eval", {}).update(ae)
                    epoch_results["alpaca_eval"]["stage"] = "end_of_training"
                    # Headline final-print so the metric is impossible to miss in the run log.
                    logger.info(
                        f"🏁 Final AlpacaEval: win_rate={ae.get('alpaca_eval/win_rate', 0):.4f}, "
                        f"preferred_rate={ae.get('alpaca_eval/preferred_rate', 0):.4f}, "
                        f"non_tie_win_rate={ae.get('alpaca_eval/non_tie_win_rate', 0):.4f}"
                    )
                    if self.use_wandb:
                        try:
                            import wandb as _wb
                            _wb.log({**ae, "alpaca_eval/stage": "end_of_training"})
                            # Also push as wandb summary so the headline number is on the run card.
                            try:
                                _wb.run.summary["alpaca_eval/final_win_rate"] = ae.get("alpaca_eval/win_rate", 0)
                                _wb.run.summary["alpaca_eval/final_preferred_rate"] = ae.get("alpaca_eval/preferred_rate", 0)
                            except Exception:
                                pass
                        except Exception as _e:
                            logger.warning(f"wandb log failed for AlpacaEval: {_e}")
                else:
                    logger.warning(f"AlpacaEval skipped: {ae['error']}")
            except Exception as _e:
                logger.error(f"AlpacaEval raised: {_e}", exc_info=True)

        return epoch_results

    def get_available_memory_gb(self) -> float:
        """Get available GPU memory in GB"""
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            # For MPS, we'll use a conservative estimate
            return 8.0  # Conservative estimate for Apple Silicon
        else:
            return 0.0

    def get_free_memory_gb(self) -> float:
        """Get free GPU memory in GB"""
        if torch.cuda.is_available():
            total_memory = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            allocated_memory = torch.cuda.memory_allocated(0) / 1024 ** 3
            return total_memory - allocated_memory
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            # For MPS, we'll use a conservative estimate
            return 4.0  # Conservative estimate
        else:
            return 0.0

    def calculate_optimal_batch_size(self, target_effective_batch_size: int, current_batch_size: int = None) -> tuple:
        """
        Calculate optimal batch size based on available memory and target effective batch size.
        Returns (physical_batch_size, gradient_accumulation_steps)
        """
        if current_batch_size is None:
            current_batch_size = 1

        # Get memory info
        total_memory_gb = self.get_available_memory_gb()
        free_memory_gb = self.get_free_memory_gb()

        # Estimate memory per sample based on training method
        if self.use_lora:
            # LoRA is much more memory efficient
            estimated_memory_per_sample_gb = 0.01  # ~10MB per sample for LoRA
        else:
            # Full fine-tuning requires much more memory per sample
            # For Qwen2-7B with full fine-tuning, estimate ~0.3-0.5 GB per sample
            estimated_memory_per_sample_gb = 0.4  # ~400MB per sample for full fine-tuning

        # Calculate maximum safe batch size based on available memory
        if self.use_lora:
            # Reserve 20% of memory for model weights and other operations
            safe_memory_gb = free_memory_gb * 0.8
        else:
            # For full fine-tuning, be more conservative - reserve 40% for model weights
            safe_memory_gb = free_memory_gb * 0.6
        max_batch_size = int(safe_memory_gb / estimated_memory_per_sample_gb)

        # Start with current batch size or a reasonable default
        if current_batch_size <= 0:
            if self.use_lora:
                current_batch_size = min(8, max_batch_size)
            else:
                # For full fine-tuning, start very conservatively
                current_batch_size = min(1, max_batch_size)

        # Try to increase batch size if we have memory
        if current_batch_size < max_batch_size and current_batch_size < target_effective_batch_size:
            # Try doubling the batch size, but don't exceed max
            new_batch_size = min(current_batch_size * 2, max_batch_size, target_effective_batch_size)
        else:
            new_batch_size = current_batch_size

        # Ensure minimum reasonable batch size
        new_batch_size = max(4, new_batch_size)  # Minimum batch size of 4

        # Calculate gradient accumulation to maintain effective batch size
        grad_accumulation = max(1, target_effective_batch_size // new_batch_size)

        logger.info(f"Training method: {'Full fine-tuning' if not self.use_lora else 'LoRA'}")
        logger.info(f"Memory: {free_memory_gb:.1f}GB free / {total_memory_gb:.1f}GB total")
        logger.info(f"Memory per sample estimate: {estimated_memory_per_sample_gb:.3f}GB")
        logger.info(f"Safe memory for batching: {safe_memory_gb:.1f}GB")
        logger.info(f"Max safe batch size: {max_batch_size}")
        logger.info(f"Optimal batch size: {new_batch_size} (max safe: {max_batch_size})")
        logger.info(f"Gradient accumulation: {grad_accumulation}")
        logger.info(f"Effective batch size: {new_batch_size * grad_accumulation}")

        return new_batch_size, grad_accumulation

    def train_with_dynamic_batch_size(self, streaming_dataset) -> Dict:
        """Train with dynamic batch size that adapts to available memory"""
        logger.info("🚀 Starting dynamic batch size training...")

        # Start with conservative settings
        current_batch_size = 1
        target_effective_batch_size = self.batch_size

        # Calculate initial optimal batch size
        optimal_batch_size, grad_accumulation = self.calculate_optimal_batch_size(
            target_effective_batch_size, current_batch_size
        )

        max_attempts = 5  # Maximum attempts to find optimal batch size
        attempt = 0

        while attempt < max_attempts:
            try:
                logger.info(f"🔄 Training attempt {attempt + 1}/{max_attempts}")
                logger.info(f"   Batch size: {optimal_batch_size}, Grad accumulation: {grad_accumulation}")
                logger.info(f"   Effective batch size: {optimal_batch_size * grad_accumulation}")

                # Clear memory before attempt
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()

                # Try training with current settings
                return self.train_and_monitor(
                    streaming_dataset,
                    override_batch_size=optimal_batch_size,
                    override_grad_acc=grad_accumulation
                )

            except RuntimeError as e:
                error_msg = str(e).lower()
                if "out of memory" in error_msg or "oom" in error_msg:
                    logger.warning(f"💥 OOM error in attempt {attempt + 1}: {str(e)}")

                    # Clear cache aggressively
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                        torch.mps.empty_cache()

                    # Reduce batch size for next attempt (more aggressive for full fine-tuning)
                    if self.use_lora:
                        optimal_batch_size = max(1, optimal_batch_size // 2)
                    else:
                        # For full fine-tuning, be more aggressive with reduction
                        optimal_batch_size = max(1, optimal_batch_size // 4)  # Reduce by 75%

                    grad_accumulation = max(1, target_effective_batch_size // optimal_batch_size)

                    logger.info(f"📉 Reduced batch size to {optimal_batch_size}")
                    logger.info(f"📉 Adjusted grad accumulation to {grad_accumulation}")

                    attempt += 1

                    if attempt >= max_attempts:
                        logger.error("❌ All dynamic batch size attempts failed. Using minimal settings.")
                        return self.train_and_monitor(
                            streaming_dataset,
                            override_batch_size=1,
                            override_grad_acc=target_effective_batch_size
                        )
                else:
                    # Not an OOM error, re-raise
                    logger.error(f"❌ Non-OOM error: {str(e)}")
                    raise

        # Fallback to minimal settings
        logger.warning("⚠️ Falling back to minimal batch size settings")
        return self.train_and_monitor(
            streaming_dataset,
            override_batch_size=1,
            override_grad_acc=target_effective_batch_size
        )
