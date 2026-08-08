"""The SliCK fine-tuning experiment.

`SliCKHallucinationExperiment` is assembled from focused mixins, one per
concern; see the sibling modules in this package. Only construction
(`__init__`) and the top-level driver (`run_experiment`) live here.
"""
import torch
import json
import os
import logging
import datetime
from typing import List, Dict, Optional
from pathlib import Path
from accelerate import Accelerator
import wandb
from ..utils.distributed import setup_accelerate_for_slurm

from .regularization import RegularizationMixin
from .ffn_expansion import FFNExpansionMixin
from .model_setup import ModelSetupMixin
from .data import DataMixin
from .external_data import ExternalDataMixin
from .training import TrainingMixin
from .evaluation import EvaluationMixin
from .benchmarks import BenchmarkMixin
from .reporting import ReportingMixin

logger = logging.getLogger(__name__)


class SliCKHallucinationExperiment(
    RegularizationMixin,
    FFNExpansionMixin,
    ModelSetupMixin,
    DataMixin,
    ExternalDataMixin,
    TrainingMixin,
    EvaluationMixin,
    BenchmarkMixin,
    ReportingMixin,
):
    def __init__(self,
                 model_name: str = "Qwen/Qwen2.5-1.5B",
                 classified_dataset_path: str = None,
                 output_dir: str = "./experiment_output",
                 known_ratio: float = 0.5,
                 epochs: int = 50,  # FIXED: Use 50 epochs as specified in the paper
                 batch_size: int = 128,
                 # Effective batch size (per-step size × gradient accumulation); see per_step_batch_size
                 per_step_batch_size: Optional[int] = None,
                 # If set, use as actual batch size per step; else derived (cap 32)
                 eval_batch_size: Optional[int] = None,
                 # Batch size for inference/evaluation; if None, falls back to batch_size
                 learning_rate: float = 1e-5,  # FIXED: Use 1e-5 as specified in the paper
                 weight_decay: float = 0.0,
                 # AdamW decoupled weight decay (pulls weights toward 0, NOT toward the pretrained anchor —
                 # see L2-SP for the latter). 0.0 disables. Typical SFT range: 0.0–0.1.
                 max_examples: int = None,
                 use_wandb: bool = False,
                 wandb_project: str = "hallucination-experiment",
                 wandb_run_name: str = None,
                 wandb_entity: str = None,  # If None, uses default entity
                 wandb_group: Optional[str] = None,  # Optional group for aggregating runs in wandb UI
                 use_lora: bool = True,
                 training_size: Optional[int] = None,  # If None, use as much data as possible
                 eval_size: int = 1000,  # FIXED: Add evaluation size parameter
                 lora_target_modules: List[str] = None,
                 freeze_ffn_o_proj: bool = False,
                 train_only_qkv: bool = False,
                 keep_lm_head_trainable: bool = True,  # New: fine-tune freezing strategies
                 ffn_layers_to_train: List[int] = None,  # New: control which FFN layers get LoRA
                 projection_layers_config: Dict[str, List[int]] = None,  # New: flexible projection control
                 expand_ffn_layers: bool = False,  # New: expand FFN layers
                 ffn_expansion_factor: float = 1.0,  # New: FFN expansion factor
                 ffn_layers_to_expand: List[int] = None,  # New: specific layers to expand
                 expand_without_freezing: bool = False,  # New: expand without freezing original weights
                 ffn_expand_first_n_layers: Optional[int] = None,  # New: expand FFN in first N layers
                 ffn_expand_first_fraction: Optional[float] = None,  # New: expand FFN in first X fraction of layers
                 use_orthogonal_init: bool = False,  # Initialize new weights to be orthogonal to original weights
                 use_orthogonal_regularization: bool = False,
                 # Add regularization to maintain orthogonality during training
                 orthogonal_reg_lambda: float = 1.0,  # Orthogonal regularization strength
                 trainable_parameter_groups: List[str] = None,
                 # New: explicit control over which parameter groups to train
                 # New: Mitigation strategies
                 use_ewc: bool = False,  # Elastic Weight Consolidation
                 ewc_lambda: float = 1000.0,  # EWC regularization strength
                 ewc_fisher_samples: int = 100,  # Number of samples for Fisher information
                 ewc_no_samples: bool = False,
                 # Use parameter magnitude instead of Fisher information (no samples needed)
                 ewc_fisher_source: str = "random",
                 # Where to draw FIM samples from: "random" (uniform-random token inputs, model-sampled targets — original behavior)
                 # or "test_split" (load classified test rows filtered by ewc_fisher_relations, use gold answers with answer-only loss).
                 ewc_fisher_relations: Optional[List[str]] = None,
                 # Relations to filter test-split FIM samples by. None → fall back to allowed_relations_eval, then allowed_relations.
                 ewc_fisher_categories: Optional[List[str]] = None,
                 # SliCK categories to keep when sampling the test pool (e.g. ["HighlyKnown"]).
                 # Requires the classified parquet to contain test rows with the model's category column.
                 # None → no category filter.
                 ewc_fisher_max_length: int = 256,
                 # Max tokenized sequence length for test_split FIM examples.
                 ewc_fisher_normalize: str = "none",
                 # Fisher normalization mode:
                 #   "none"       - raw empirical Fisher (default; magnitudes can be very uneven)
                 #   "per_tensor" - divide each param's Fisher by its own max (each tensor's ceiling is 1.0)
                 #   "global"     - divide all Fisher tensors by the global max (relative scale preserved, ceiling 1.0)
                 # New: L2-SP
                 use_l2sp: bool = False,
                 l2sp_lambda: float = 1e-2,
                 l2sp_snapshot_epoch: Optional[int] = None,  # if set, take anchor at this epoch instead of init
                 use_behavior_regularization: bool = False,  # Behavior Regularization
                 behavior_reg_lambda: float = 1.0,  # Behavior regularization strength
                 behavior_reg_temperature: float = 1.0,  # Temperature for behavior matching
                 # FFN expansion mode: 'parallel' (ConcatenatedFFN) or 'hidden' (true widening)
                 ffn_expansion_mode: str = "parallel",
                 # Self-distillation (snapshot teacher)
                 use_self_distill: bool = False,
                 self_distill_snapshot_epoch: Optional[int] = None,
                 self_distill_lambda: float = 0.0,
                 self_distill_temperature: float = 1.0,
                 self_distill_cache_logits: bool = False,
                 self_distill_cache_topk: float = 1.0,
                 self_distill_cache_dir: str = '',
                 # if set, write top-k cache to disk (memmap) to avoid RAM OOM for large topk
                 self_distill_teacher_on_cpu: bool = False,
                 # keep snapshot teacher on CPU to save GPU VRAM during lazy fill
                 self_distill_random_topk: bool = False,  # sample K random positions instead of top-K (for ablation)
                 self_distill_train_known_only_until_snapshot: bool = False,
                 # Train only on known examples until snapshot epoch
                 expand_ffn_after_self_distill_snapshot: bool = False,
                 # Apply FFN expansion only after self-distill snapshot (same config as expand_ffn_layers)
                 # New: Dynamic neuron pruning with group sparsity regularization
                 use_group_sparsity_pruning: bool = False,  # Enable group sparsity regularization for new neurons
                 group_sparsity_lambda: float = 1e-4,  # Group sparsity regularization strength
                 pruning_threshold: float = 1e-6,  # Threshold for considering neurons as pruned
                 pruning_eval_frequency: int = 100,  # How often to evaluate pruning (in steps)
                 eval_with_original_params: bool = False,  # Also evaluate with original parameters only
                 freeze_non_new_after_epochs: int = None,
                 higher_lr_for_new_params: bool = True,  # Whether to give higher LR to new parameters
                 higher_lr_for_trainable_ffn: bool = False,  # Whether to give higher LR to all trainable FFN parameters
                 # TriviaQA validation and training
                 validate_triviaqa: bool = False,  # Whether to validate on TriviaQA test/validation set
                 triviaqa_few_shot_examples: int = 5,
                 # Number of few-shot examples for TriviaQA (0 or use triviaqa_no_few_shot=True for no few-shot)
                 triviaqa_no_few_shot: bool = False,  # If True, evaluate TriviaQA without few-shot (prompt: Q: ... A:)
                 triviaqa_every_epoch: bool = False,  # Whether to run TriviaQA every epoch
                 triviaqa_eval_every_n_epochs: Optional[int] = None,
                 # If set, run TriviaQA on test/validation set every N epochs (Y)
                 triviaqa_train_sample_eval_every_n_epochs: Optional[int] = None,
                 # If set, every X epochs evaluate on random sample of TriviaQA train set
                 triviaqa_train_sample_size: int = 1000,
                 # Number of TriviaQA train examples to sample for train-sample eval
                 triviaqa_eval_size: Optional[int] = None,  # Number of TriviaQA examples to evaluate
                 triviaqa_training_size: Optional[int] = None,
                 # Number of TriviaQA train examples to add to training (X); 0/None = none
                 # Statement training
                 train_on_statements: bool = False,  # Whether to train on statements instead of questions
                 train_on_answer_only: bool = False,
                 # Mask question tokens in labels (loss on answer only, as in paper)
                 use_paraphrases: bool = False,  # Whether to include paraphrases in training
                 few_shot_eval: bool = False,  # Whether to use few-shot evaluation for train/dev sets
                 few_shot_eval_batch_size: int = 32,  # Batch size for few-shot eval
                 few_shot_max_new_tokens: int = 16,  # Max new tokens for few-shot eval
                 filter_unknown_from_validation: bool = False,  # Whether to filter Unknown samples from validation set
                 eval_per_relation: bool = False,  # Evaluate and report to wandb accuracy per relation on held-out set
                 eval_per_relation_highly_known_only: bool = False,
                 # When True, per-relation eval uses only HighlyKnown held-out examples
                 eval_exact_match: bool = False,
                 eval_fuzzy_threshold: float = 0.95,
                 # When True, evaluate using strict exact match only (no starts-with leniency)
                 grad_amp_factor: float = 1.0,  # Multiply loss by this before backward to amplify gradient signal
                 augment_answers: bool = False,  # Expand training answers: "France" -> "France. The answer is France."
                 augment_answers_relational: bool = False,
                 # Expand answers with relation-specific statement: "France. Paris is in France."
                 allowed_relations: Optional[List[str]] = None,
                 # Fallback for train known/unknown when _known/_unknown not set
                 allowed_relations_known: Optional[List[str]] = None,
                 # Relations for train known (HighlyKnown); None = use allowed_relations
                 allowed_relations_unknown: Optional[List[str]] = None,
                 # Relations for train unknown (Unknown); None = use allowed_relations
                 allowed_relations_eval: Optional[List[str]] = None,
                 # Relations for dev/test (held-out); None = use allowed_relations
                 include_maybe_known_in_known: bool = False,
                 # Whether to include MaybeKnown in known training set (default: only HighlyKnown)
                 use_mas: bool = False,  # Memory Aware Synapses for continual learning
                 mas_lambda: float = 1.0,  # MAS regularization strength
                 mas_importance_decay: float = 1.0,  # MAS importance decay factor (1.0 = no decay)
                 synthetic_dataset_path: Optional[str] = None,  # Path to synthetic dataset parquet file
                 synthetic_samples_count: int = 0,  # Number of synthetic samples to add to unknown set
                 compute_topk_similarity_metrics: bool = False,
                 # NTR, Spearman ρ, JSD between teacher top-k (held) and current top-k (unk)
                 compute_grad_ortho: bool = False,  # Gradient orthogonality between unk and held-out
                 topk_k_fraction: float = 0.01,  # Fraction of vocab for top-k
                 max_eval_unk: int = 500,  # Max Unknown examples for top-k metrics
                 max_eval_held_metrics: int = 500,  # Max HighlyKnown held-out for top-k metrics
                 rep_layer: int = -1,
                 # Hidden layer for representation metrics (-1 = last); ignored if rep_layer_fractions set
                 rep_layer_fractions: Optional[List[float]] = None,  # e.g. [0.25, 0.5, 0.75] for 1/4, 2/4, 3/4 of depth
                 ns_subsample: int = 200,  # Number of held examples for NS computation
                 rep_batch_size: int = 16,  # Batch size for hidden state collection
                 rep_rd_ref_epoch0: bool = False):  # Anchor RD/NS ref to epoch-0 base model even in self-distill runs
        self.model_name = model_name
        self.classified_dataset_path = classified_dataset_path
        self.output_dir = Path(output_dir)
        self.known_ratio = known_ratio
        self.epochs = epochs
        self.batch_size = batch_size
        self.per_step_batch_size = per_step_batch_size  # None = use internal cap (32); else use this as actual batch size
        self.eval_batch_size = eval_batch_size  # None = use batch_size for evaluation; else use this for inference/eval batching
        # Handle learning rate - can be a number or 'adam' for Adam's default
        if isinstance(learning_rate, str) and learning_rate.lower() == 'adam':
            self.learning_rate = 1e-3  # Adam's default learning rate
            self.use_adam_default_lr = True
        else:
            self.learning_rate = float(learning_rate)
            self.use_adam_default_lr = False
        self.weight_decay = float(weight_decay)
        self.max_examples = max_examples
        self.use_wandb = use_wandb
        self.wandb_project = wandb_project
        self.wandb_run_name = wandb_run_name
        self.wandb_entity = wandb_entity
        self.wandb_group = wandb_group
        self.use_lora = use_lora
        self.training_size = training_size  # FIXED: Store training size
        self.lora_target_modules = lora_target_modules  # FIXED: Store LoRA target modules
        self.freeze_ffn_o_proj = freeze_ffn_o_proj
        self.train_only_qkv = train_only_qkv
        self.keep_lm_head_trainable = keep_lm_head_trainable
        self.ffn_layers_to_train = ffn_layers_to_train  # New: store FFN layers to train
        self.projection_layers_config = projection_layers_config  # New: store flexible projection config
        self.expand_ffn_layers = expand_ffn_layers  # New: store FFN expansion flag
        self.ffn_expansion_factor = ffn_expansion_factor  # New: store FFN expansion factor
        self.ffn_layers_to_expand = ffn_layers_to_expand  # New: store FFN layers to expand
        self.expand_without_freezing = expand_without_freezing  # New: store expand without freezing flag
        self.ffn_expand_first_n_layers = ffn_expand_first_n_layers
        self.ffn_expand_first_fraction = ffn_expand_first_fraction
        self.use_orthogonal_init = use_orthogonal_init
        self.use_orthogonal_regularization = use_orthogonal_regularization
        self.orthogonal_reg_lambda = orthogonal_reg_lambda
        self.trainable_parameter_groups = trainable_parameter_groups  # New: store trainable parameter groups

        # Mitigation strategies
        self.use_ewc = use_ewc  # Elastic Weight Consolidation
        self.ewc_lambda = ewc_lambda  # EWC regularization strength
        self.ewc_fisher_samples = ewc_fisher_samples  # Number of samples for Fisher information
        self.ewc_no_samples = ewc_no_samples  # Use parameter magnitude instead of Fisher information
        self.ewc_fisher_source = ewc_fisher_source
        self.ewc_fisher_relations = ewc_fisher_relations
        self.ewc_fisher_categories = ewc_fisher_categories
        self.ewc_fisher_max_length = ewc_fisher_max_length
        self.ewc_fisher_normalize = ewc_fisher_normalize
        self._ewc_test_pool_cache: Optional[List[Dict]] = None  # lazy-loaded test-split pool
        self.use_behavior_regularization = use_behavior_regularization  # Behavior Regularization
        # L2-SP
        self.use_l2sp = use_l2sp
        self.l2sp_lambda = l2sp_lambda
        self.l2sp_snapshot_epoch = l2sp_snapshot_epoch
        self._l2sp_snapshot_done = False
        self.behavior_reg_lambda = behavior_reg_lambda  # Behavior regularization strength
        self.behavior_reg_temperature = behavior_reg_temperature  # Temperature for behavior matching
        self.ffn_expansion_mode = ffn_expansion_mode if ffn_expansion_mode in ("parallel", "hidden") else "parallel"

        # Self-distillation configuration
        self.use_self_distill = use_self_distill
        self.self_distill_snapshot_epoch = self_distill_snapshot_epoch
        self.self_distill_lambda = self_distill_lambda
        self.self_distill_temperature = self_distill_temperature
        self.self_distill_cache_logits = self_distill_cache_logits
        self.self_distill_cache_topk = float(self_distill_cache_topk)
        self.self_distill_cache_dir = str(self_distill_cache_dir) if self_distill_cache_dir else ''
        self.self_distill_teacher_on_cpu = self_distill_teacher_on_cpu
        self.self_distill_random_topk = self_distill_random_topk
        self.self_distill_train_known_only_until_snapshot = self_distill_train_known_only_until_snapshot
        self._self_distill_teacher = None
        self._self_distill_snapshot_done = False
        self._self_distill_cache = {}
        # disk-based memmap cache state (populated only when self_distill_cache_dir is set)
        self._self_distill_id_to_row = None
        self._self_distill_indices_mm = None
        self._self_distill_values_mm = None
        self._self_distill_active_logged = False  # log distillation mode once when it first activates
        self._self_distill_mm_shape = None  # (N, S, K)
        self._known_only_dataset = None  # Will store known-only dataset if needed
        self.expand_ffn_after_self_distill_snapshot = expand_ffn_after_self_distill_snapshot

        # Dynamic neuron pruning with group sparsity regularization
        self.use_group_sparsity_pruning = use_group_sparsity_pruning  # Enable group sparsity regularization for new neurons
        self.group_sparsity_lambda = group_sparsity_lambda  # Group sparsity regularization strength
        self.pruning_threshold = pruning_threshold  # Threshold for considering neurons as pruned
        self.pruning_eval_frequency = pruning_eval_frequency  # How often to evaluate pruning (in steps)
        self.eval_with_original_params = eval_with_original_params  # Also evaluate with original parameters only
        self.freeze_non_new_after_epochs = freeze_non_new_after_epochs
        self.higher_lr_for_new_params = higher_lr_for_new_params
        self.higher_lr_for_trainable_ffn = higher_lr_for_trainable_ffn

        # TriviaQA validation and training
        self.validate_triviaqa = validate_triviaqa
        self.triviaqa_few_shot_examples = triviaqa_few_shot_examples
        self.triviaqa_no_few_shot = triviaqa_no_few_shot
        self.triviaqa_every_epoch = triviaqa_every_epoch
        self.triviaqa_eval_every_n_epochs = triviaqa_eval_every_n_epochs
        self.triviaqa_train_sample_eval_every_n_epochs = triviaqa_train_sample_eval_every_n_epochs
        self.triviaqa_train_sample_size = triviaqa_train_sample_size
        self.triviaqa_eval_size = triviaqa_eval_size
        self.triviaqa_training_size = triviaqa_training_size if triviaqa_training_size else 0

        # Statement training
        self.train_on_statements = train_on_statements
        self.train_on_answer_only = train_on_answer_only
        self.use_paraphrases = use_paraphrases
        self.few_shot_eval = few_shot_eval
        # Few-shot eval performance controls
        self.few_shot_eval_batch_size: int = few_shot_eval_batch_size
        self.few_shot_max_new_tokens: int = few_shot_max_new_tokens
        self.filter_unknown_from_validation = filter_unknown_from_validation
        self.eval_per_relation = eval_per_relation
        self.eval_per_relation_highly_known_only = eval_per_relation_highly_known_only
        self.eval_exact_match = eval_exact_match
        self.eval_fuzzy_threshold = float(eval_fuzzy_threshold)
        # AlpacaEval LLM-as-judge (TogetherAI). Off by default; enable with --run_alpaca_eval.
        self.run_alpaca_eval = False
        self.alpaca_eval_n_instructions = 0  # 0 = full 805
        self.alpaca_eval_every_n_epochs = 0  # 0 = end-of-training only
        self.alpaca_eval_judge_model = "meta-llama/Llama-3.3-70B-Instruct-Turbo"
        self.grad_amp_factor = grad_amp_factor
        self.augment_answers = augment_answers
        self.augment_answers_relational = augment_answers_relational
        self.allowed_relations = allowed_relations if allowed_relations else None
        self.allowed_relations_known = allowed_relations_known if allowed_relations_known is not None else None
        self.allowed_relations_unknown = allowed_relations_unknown if allowed_relations_unknown is not None else None
        self.allowed_relations_eval = allowed_relations_eval if allowed_relations_eval else None  # Held-out eval; if None, fall back to allowed_relations
        self.include_maybe_known_in_known = include_maybe_known_in_known
        self.use_mas = use_mas
        self.mas_lambda = mas_lambda
        self.mas_importance_decay = mas_importance_decay
        self.synthetic_dataset_path = synthetic_dataset_path
        self.synthetic_samples_count = synthetic_samples_count
        self.compute_topk_similarity_metrics = compute_topk_similarity_metrics
        self.compute_grad_ortho = compute_grad_ortho
        self.topk_k_fraction = topk_k_fraction
        self.max_eval_unk = max_eval_unk
        self.max_eval_held_metrics = max_eval_held_metrics
        self.rep_layer = rep_layer
        self.rep_layer_fractions = rep_layer_fractions  # e.g. [0.25, 0.5, 0.75] for 1/4, 2/4, 3/4
        self.ns_subsample = ns_subsample
        self.rep_batch_size = rep_batch_size
        self.rep_rd_ref_epoch0 = rep_rd_ref_epoch0
        self._topk_teacher_model = None  # Lazy-loaded base model for top-k metrics when original_model not available
        self._did_freeze_non_new = False

        # Initialize EWC attributes to prevent AttributeError
        self.ewc_params = {}
        self.fisher_info = {}
        # Initialize MAS attributes
        self.mas_params = {}
        self.mas_importance = {}
        # Initialize L2-SP snapshots
        self.l2sp_params = {}
        self._l2sp_warned_empty = False
        self.original_model = None
        self.parameter_name_mapping = {}

        # Initialize pruning tracking attributes
        self.pruning_stats = {
            'total_new_neurons': 0,
            'pruned_neurons': 0,
            'pruning_percentage': 0.0,
            'step_count': 0,
            'last_pruning_eval_step': 0
        }

        # Store eval_size as string to handle percentages, "all", and absolute numbers
        if isinstance(eval_size, str):
            self.eval_size = eval_size
        else:
            self.eval_size = str(eval_size) if eval_size is not None else None
        self.quiet_logging = False  # Will be set by main function

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Configure file logging early so all logs are captured from the beginning
        try:
            if not hasattr(self, "_file_log_handler"):
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                self.log_file = self.output_dir / f"experiment_{timestamp}.log"
                file_handler = logging.FileHandler(self.log_file, encoding='utf-8')
                file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
                logger.addHandler(file_handler)
                self._file_log_handler = file_handler
                logger.info(f"File logging initialized at {self.log_file}")
        except Exception as e:
            logger.warning(f"Failed to initialize file logging: {e}")

        logger.info(f"Initializing SliCK Hallucination Experiment:")
        logger.info(f"  Model: {self.model_name}")
        logger.info(f"  Dataset: {self.classified_dataset_path}")
        logger.info(f"  Output: {self.output_dir}")
        logger.info(f"  Known ratio: {self.known_ratio}")
        train_size_str = "all" if self.training_size is None else str(self.training_size)
        logger.info(f"  Training size: {train_size_str}")
        eval_size_str = "all" if self.eval_size is None else self.eval_size
        logger.info(f"  Evaluation size: {eval_size_str}")
        logger.info(f"  Epochs: {self.epochs}")
        logger.info(f"  Batch size (effective): {self.batch_size}")
        if self.per_step_batch_size is not None:
            logger.info(f"  Per-step batch size: {self.per_step_batch_size}")
        if self.eval_batch_size is not None:
            logger.info(f"  Eval/inference batch size: {self.eval_batch_size}")
        logger.info(f"  Learning rate: {self.learning_rate}")
        logger.info(f"  Wandb logging: {self.use_wandb}")
        if self.use_wandb:
            logger.info(f"  Wandb project: {self.wandb_project}")
            logger.info(f"  Wandb run name: {self.wandb_run_name}")
            logger.info(f"  Wandb entity: {self.wandb_entity or 'default'}")
            if self.wandb_group:
                logger.info(f"  Wandb group: {self.wandb_group}")
        logger.info(f"  Using LoRA: {self.use_lora}")
        if self.allowed_relations_known is not None:
            logger.info(f"  Train known relations: {self.allowed_relations_known}")
        if self.allowed_relations_unknown is not None:
            logger.info(f"  Train unknown relations: {self.allowed_relations_unknown}")
        if self.allowed_relations_eval is not None:
            logger.info(f"  Eval (dev/test) relations: {self.allowed_relations_eval}")
        if self.allowed_relations is not None and self.allowed_relations_known is None and self.allowed_relations_unknown is None:
            logger.info(f"  Allowed relations (train known+unknown): {self.allowed_relations}")
        if getattr(self, 'triviaqa_training_size', 0):
            logger.info(
                f"  TriviaQA training samples: {self.triviaqa_training_size} (unclassified; added to train set)")
        if self.synthetic_dataset_path and self.synthetic_samples_count > 0:
            logger.info(
                f"  Synthetic unknown: path={self.synthetic_dataset_path}, count={self.synthetic_samples_count}")
        else:
            logger.info(
                f"  Synthetic unknown: disabled (path={self.synthetic_dataset_path!r}, count={self.synthetic_samples_count})")
        if self.use_lora and self.lora_target_modules:
            logger.info(f"  LoRA target modules: {self.lora_target_modules}")
        if self.use_lora and self.ffn_layers_to_train is not None:
            logger.info(f"  FFN layers to train: {self.ffn_layers_to_train}")
        if self.use_lora and self.projection_layers_config is not None:
            logger.info(f"  Projection layers config: {self.projection_layers_config}")
        # Check for incompatible FFN expansion with LoRA
        if (self.expand_ffn_layers or self.expand_ffn_after_self_distill_snapshot) and self.use_lora:
            logger.error(
                "❌ INCOMPATIBLE CONFIGURATION: --expand_ffn_layers / --expand_ffn_after_self_distill_snapshot requires --no_lora")
            logger.error("❌ FFN expansion only works with full fine-tuning, not with LoRA")
            logger.error("❌ Please add --no_lora to use FFN expansion, or remove the expansion flags to use LoRA")
            raise ValueError(
                "FFN expansion is incompatible with LoRA. Use --no_lora with expansion, or remove expansion flags to use LoRA.")
        # Delayed expansion requires self-distillation snapshot
        if self.expand_ffn_after_self_distill_snapshot:
            if not self.use_self_distill or self.self_distill_snapshot_epoch is None:
                logger.error(
                    "❌ expand_ffn_after_self_distill_snapshot requires use_self_distill and self_distill_snapshot_epoch")
                raise ValueError(
                    "expand_ffn_after_self_distill_snapshot requires use_self_distill and self_distill_snapshot_epoch")
            if self.expand_ffn_layers:
                logger.error(
                    "❌ Use either expand_ffn_layers (expand at setup) or expand_ffn_after_self_distill_snapshot (expand after snapshot), not both")
                raise ValueError("Use either expand_ffn_layers or expand_ffn_after_self_distill_snapshot, not both")

        if not self.use_lora:
            logger.warning("⚠️  Full fine-tuning requires significant GPU memory!")
            logger.warning("⚠️  For Qwen2-7B, you may need 80GB+ GPU or use LoRA instead.")
            if self.expand_ffn_layers:
                logger.info(f"  FFN expansion enabled: factor={self.ffn_expansion_factor}")
                if self.ffn_layers_to_expand is not None:
                    logger.info(f"  FFN layers to expand: {self.ffn_layers_to_expand}")
                else:
                    logger.info(f"  FFN layers to expand: all layers")
                if self.expand_without_freezing:
                    logger.info(f"  Expand without freezing: original FFN weights will also be trained")
                if self.use_orthogonal_init:
                    logger.info(f"  Orthogonal initialization: new weights will be orthogonal to original weights")
                if self.use_orthogonal_regularization:
                    logger.info(f"  Orthogonal regularization: lambda={self.orthogonal_reg_lambda}")
                else:
                    logger.info(f"  Selective training: only new neurons + QKV + LM head will be trained")

        # Log mitigation strategies
        if self.use_ewc:
            if self.ewc_no_samples:
                logger.info(f"  EWC enabled: lambda={self.ewc_lambda}, mode=no-samples (parameter magnitude)")
            else:
                logger.info(
                    f"  EWC enabled: lambda={self.ewc_lambda}, fisher_samples={self.ewc_fisher_samples}, "
                    f"fisher_source={self.ewc_fisher_source}, fisher_normalize={self.ewc_fisher_normalize}"
                )
        if self.use_mas:
            logger.info(f"  MAS enabled: lambda={self.mas_lambda}, importance_decay={self.mas_importance_decay}")
        if self.use_behavior_regularization:
            logger.info(
                f"  Behavior Regularization enabled: lambda={self.behavior_reg_lambda}, temperature={self.behavior_reg_temperature}")
        if self.use_self_distill:
            logger.info(
                f"  Self-Distillation enabled: lambda={self.self_distill_lambda}, temperature={self.self_distill_temperature}, snapshot_epoch={self.self_distill_snapshot_epoch}")
        if self.expand_ffn_after_self_distill_snapshot:
            logger.info(
                f"  FFN expansion after self-distill snapshot: will expand at end of epoch {self.self_distill_snapshot_epoch} (factor={self.ffn_expansion_factor}, mode={self.ffn_expansion_mode})")
        if self.use_l2sp:
            if self.l2sp_snapshot_epoch is not None:
                logger.info(
                    f"  L2-SP enabled: lambda={self.l2sp_lambda}, anchor=snapshot at epoch {self.l2sp_snapshot_epoch} (no regularization before that epoch)")
            else:
                logger.info(
                    f"  L2-SP enabled: lambda={self.l2sp_lambda}, anchor=initial model (regularizes from start)")
        if self.use_group_sparsity_pruning:
            logger.info(
                f"  Group Sparsity Pruning enabled: lambda={self.group_sparsity_lambda}, threshold={self.pruning_threshold}, eval_freq={self.pruning_eval_frequency}")
        if self.expand_ffn_layers:
            logger.info(f"  FFN expansion mode: {self.ffn_expansion_mode}")

        # Device detection and optimization
        if torch.cuda.is_available():
            self.device = "cuda"
            logger.info("Using CUDA with optimizations")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = "mps"
            logger.info("Using MPS (Apple Silicon)")
        else:
            self.device = "cpu"
            logger.info("Using CPU")

        self.model = None
        self.tokenizer = None

        # Auto-configure Accelerate for SLURM if needed
        slurm_gpus = setup_accelerate_for_slurm("bf16" if torch.cuda.is_available() else "no")

        # Check if we should force single-GPU mode (for debugging or stability)
        force_single_gpu = os.environ.get('FORCE_SINGLE_GPU', 'false').lower() == 'true'
        if force_single_gpu:
            logger.info("🔄 Forcing single-GPU mode due to FORCE_SINGLE_GPU environment variable")
            os.environ['CUDA_VISIBLE_DEVICES'] = '0'

        # Initialize Accelerator for multi-GPU support with fallback
        try:
            self.accelerator = Accelerator(
                mixed_precision='bf16' if torch.cuda.is_available() else 'no',
                gradient_accumulation_steps=max(4, self.batch_size),
                log_with="wandb" if self.use_wandb else None,  # Enable wandb logging if requested
                project_dir=str(self.output_dir)
            )
            logger.info(f"Accelerator initialized with {self.accelerator.num_processes} processes")
        except Exception as e:
            logger.warning(f"Failed to initialize multi-GPU Accelerator: {e}")
            logger.info("Falling back to single-GPU mode")
            # Force single-GPU mode
            os.environ['CUDA_VISIBLE_DEVICES'] = '0'
            self.accelerator = Accelerator(
                mixed_precision='bf16' if torch.cuda.is_available() else 'no',
                gradient_accumulation_steps=max(4, self.batch_size),
                log_with="wandb" if self.use_wandb else None,
                project_dir=str(self.output_dir)
            )

        if self.accelerator.is_main_process:
            logger.info(f"Using device: {self.accelerator.device}")
            logger.info(f"Mixed precision: {self.accelerator.mixed_precision}")
            if slurm_gpus:
                logger.info(f"🎯 SLURM multi-GPU mode: {slurm_gpus} GPUs detected")
        self.train_dataset = None
        self.eval_datasets = {}
        self.results = {
            "epoch_metrics": [],
            "known_accuracies": [],
            "unknown_accuracies": [],
            "general_accuracies": []
        }

        # Initialize wandb: main process logs normally; other ranks use disabled mode
        # so wandb.log() calls on non-main ranks are silent no-ops instead of errors.
        if self.use_wandb:
            if self.accelerator.is_main_process:
                self.init_wandb()
            else:
                import wandb as _wandb
                _wandb.init(mode="disabled")

    def run_experiment(self) -> Dict:
        """Run the complete experiment using pre-loaded SliCK data"""
        logger.info("Starting SliCK-based hallucination experiment")
        logger.info("=" * 50)

        # Validate that data has been loaded
        if self.train_dataset is None:
            raise ValueError("Training dataset not loaded. Call create_training_datasets() first.")

        if self.model is None:
            raise ValueError("Model not loaded. Call setup_model_and_tokenizer() first.")

        # For Parquet files, use direct streaming without loading full dataset
        if isinstance(self.classified_dataset_path, str) and self.classified_dataset_path.endswith('.parquet'):
            logger.info("Using direct Parquet streaming - no full dataset loading")
            results = self.train_with_parquet_streaming()
        else:
            # Train and monitor the model with automatic fallback
            logger.info(f"Training with {len(self.train_dataset)} examples")
            results = self.train_and_monitor_with_fallback(self.train_dataset)

        # Save results to output directory
        results_file = self.output_dir / "experiment_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {results_file}")

        # Log results file to wandb
        if self.use_wandb:
            wandb.save(str(results_file))

        # Run TriviaQA validation if requested
        if self.validate_triviaqa:
            logger.info("Running TriviaQA validation...")
            triviaqa_results = self.evaluate_triviaqa()
            results.update(triviaqa_results)

            # Save updated results with TriviaQA
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
            logger.info(f"Updated results with TriviaQA validation saved to {results_file}")

            # Log TriviaQA results to wandb with eval/triviaqa/ prefix
            if self.use_wandb and "error" not in triviaqa_results:
                self._log_triviaqa_to_wandb(triviaqa_results)

        # Finish wandb session after all logging is complete
        if self.use_wandb:
            wandb.finish()
            logger.info("Wandb run completed and logged")

        return results
