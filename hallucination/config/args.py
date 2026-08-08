"""Command-line interface for the fine-tuning experiment.
"""

import argparse
from typing import List, Optional


def parse_arguments():
    """Parse command line arguments for the experiment."""
    parser = argparse.ArgumentParser(
        description="SliCK-Based Hallucination Experiment - Configurable for Different Environments"
    )

    # Model and data arguments
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-1.5B",
        help="HuggingFace model name (default: Qwen/Qwen2.5-1.5B)"
    )

    parser.add_argument(
        "--classified_dataset",
        type=str,
        required=False,
        default=None,
        help="Path to the SliCK-classified dataset JSON/parquet file. Required unless --triviaqa_only is set."
    )

    parser.add_argument(
        "--original_dataset_path",
        type=str,
        default=None,
        help="Path to the original ENTITYQUESTIONS dataset (for dev split evaluation). If not provided, will try to auto-detect from classified dataset path."
    )

    parser.add_argument(
        "--allowed_relations",
        type=str,
        default=None,
        help="Comma-separated list of relations for TRAIN when not using --allowed_relations_known/unknown. Fallback for both known and unknown."
    )
    parser.add_argument(
        "--allowed_relations_known",
        type=str,
        default=None,
        help="Comma-separated list of relations for TRAIN KNOWN (HighlyKnown) only. E.g. P176,P740,P495. If set, overrides --allowed_relations for known."
    )
    parser.add_argument(
        "--allowed_relations_unknown",
        type=str,
        default=None,
        help="Comma-separated list of relations for TRAIN UNKNOWN only. E.g. P740,P495. If set, overrides --allowed_relations for unknown."
    )
    parser.add_argument(
        "--allowed_relations_eval",
        type=str,
        default=None,
        help="Comma-separated list of relations for DEV/TEST (held-out). E.g. P176,P740,P495. If not provided, uses --allowed_relations for eval."
    )

    parser.add_argument(
        "--synthetic_dataset_path",
        type=str,
        default=None,
        help="Path to synthetic dataset parquet file to add to unknown training set"
    )

    parser.add_argument(
        "--synthetic_samples_count",
        type=int,
        default=0,
        help="Number of synthetic samples to add to unknown training set (default: 0)"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./experiment_output",
        help="Output directory for results and model (default: ./experiment_output)"
    )

    # Training configuration
    parser.add_argument(
        "--known_ratio",
        type=float,
        default=0.5,
        help="Ratio of known to unknown facts in training (default: 0.5)"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3)"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Effective batch size for training (per-step batch × gradient accumulation). Default: 4. When large (e.g. 2048), code uses gradient accumulation; use --per_step_batch_size to set actual batch size."
    )
    parser.add_argument(
        "--per_step_batch_size",
        type=int,
        default=None,
        help="Actual batch size per training step (micro-batch). If set, gradient accumulation steps = ceil(batch_size / per_step_batch_size). If unset, per-step batch is capped at 32 for memory. E.g. --batch_size 2048 --per_step_batch_size 128 gives 16 grad accum steps."
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=None,
        help="Batch size for inference/evaluation (dev/train accuracy). If unset, uses --batch_size. E.g. --batch_size 2048 --eval_batch_size 256: train with effective 2048, evaluate in batches of 256."
    )

    parser.add_argument(
        "--learning_rate",
        type=str,
        default="5e-5",  # FIXED: Use lower learning rate like paper
        help="Learning rate (default: 5e-5). Use 'adam' to use Adam's default learning rate (1e-3)"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help=(
            "AdamW decoupled weight decay (pulls weights toward 0). Default: 0.0 (disabled). "
            "Typical SFT range: 0.01 (HuggingFace Trainer default, mild) to 0.1 (LLaMA pretraining). "
            "Note: this anchors at zero, NOT at the pretrained model — for the latter use --use_l2sp."
        ),
    )

    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Maximum number of examples to use (default: all)"
    )

    parser.add_argument(
        "--training_size",
        type=int,
        default=None,
        help="Number of examples to use for training (default: all available)"
    )

    parser.add_argument(
        "--eval_size",
        type=str,
        default="0.1",
        help="Evaluation size: 'all' for all data, percentage 0.0-1.0 for percentage of training data, or integer for absolute number (default: 0.1 = 10%%)"
    )

    parser.add_argument(
        "--lora_target_modules",
        type=str,
        nargs='+',
        default=None,
        help="LoRA target modules to use (e.g., 'q_proj' 'v_proj' 'k_proj'). If not specified, uses adaptive defaults."
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=0,
        help=(
            "Explicit LoRA rank (r). 0 (default) = use the adaptive value based on GPU count "
            "(1 GPU → 8, 2-3 → 12, 4+ → 16). Common explicit choices: 4, 8, 16, 32, 64."
        ),
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=0,
        help=(
            "Explicit LoRA alpha. 0 (default) = follow the 2×rank convention. "
            "Only meaningful when --lora_rank is also set explicitly."
        ),
    )

    parser.add_argument(
        "--ffn_layers_to_train",
        type=int,
        nargs='+',
        default=None,
        help="Specific FFN layers to train with LoRA (e.g., 0 1 2 for layers 0, 1, 2). If not specified, all FFN layers are trained. QKV layers are always trained"
    )

    parser.add_argument(
        "--projection_layers_config",
        type=str,
        default=None,
        help="Flexible projection configuration as JSON string. Format: '{\"q_proj\": [-1], \"k_proj\": [-1], \"v_proj\": [-1], \"o_proj\": [0,1,2], \"gate_proj\": [10,11,12], \"up_proj\": [10,11,12], \"down_proj\": [10,11,12]}'. Use [-1] for all layers, [] for none, or specific layer numbers."
    )

    # Experiment options
    parser.add_argument(
        "--save_model",
        action="store_true",
        help="Save the fine-tuned model"
    )

    parser.add_argument(
        "--plot_results",
        action="store_true",
        help="Generate and save result plots"
    )

    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )

    parser.add_argument(
        "--multi_gpu",
        action="store_true",
        help="Enable multi-GPU training using Accelerate"
    )

    parser.add_argument(
        "--dynamic_batch_size",
        action="store_true",
        default=True,
        help="Enable dynamic batch size adjustment based on available memory (default: True)"
    )

    parser.add_argument(
        "--static_batch_size",
        action="store_true",
        help="Disable dynamic batch size and use static batch size (overrides --dynamic_batch_size)"
    )

    # Wandb logging options
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Enable Weights & Biases logging"
    )

    parser.add_argument(
        "--wandb_project",
        type=str,
        default="hallucination-experiment",
        help="Wandb project name (default: hallucination-experiment)"
    )

    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default=None,
        help="Wandb run name (default: auto-generated)"
    )

    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="Wandb entity/team name (default: uses default entity). Use 'guykap12-hebrew-university-of-jerusalem' for Hebrew University team entity (not the organization name with '-org')."
    )
    parser.add_argument(
        "--wandb_group",
        type=str,
        default=None,
        help="Wandb group name for aggregating runs in the UI (e.g. by experiment or sweep)."
    )

    # Training method options
    parser.add_argument(
        "--no_lora",
        action="store_true",
        help="Disable LoRA and use full fine-tuning instead"
    )

    # Freezing options for full fine-tuning
    parser.add_argument(
        "--freeze_ffn_o_proj",
        action="store_true",
        help="Freeze FFN layers (gate_proj, up_proj, down_proj) and o_proj during full fine-tuning"
    )
    parser.add_argument(
        "--train_only_qkv",
        action="store_true",
        help="Train only q_proj, k_proj, v_proj (and optionally lm_head) during full fine-tuning"
    )
    parser.add_argument(
        "--no_train_lm_head",
        action="store_true",
        help="When used with --train_only_qkv, also freeze lm_head"
    )

    # FFN expansion options for full fine-tuning
    parser.add_argument(
        "--expand_ffn_layers",
        action="store_true",
        help="Expand FFN layers by adding new neurons and train only new neurons + QKV"
    )
    parser.add_argument(
        "--expand_without_freezing",
        action="store_true",
        help="When expanding FFN layers, also train original FFN weights (don't freeze them)"
    )
    parser.add_argument(
        "--higher_lr_for_new_params",
        action="store_true",
        default=True,
        help="Give higher learning rate (5x) to new parameters vs base parameters (default: True)"
    )
    parser.add_argument(
        "--no_higher_lr_for_new_params",
        action="store_true",
        help="Disable higher learning rate for new parameters (use same LR for all)"
    )
    parser.add_argument(
        "--higher_lr_for_trainable_ffn",
        action="store_true",
        help="Give higher learning rate (5x) to all trainable FFN parameters (both new and base if not frozen)"
    )
    parser.add_argument(
        "--ffn_expansion_factor",
        type=float,
        default=1.0,
        help="Expansion factor for FFN layers (e.g., 1.0 = double the size, 0.5 = 50%% increase, 0.25 = 25%% increase)"
    )
    parser.add_argument(
        "--ffn_layers_to_expand",
        type=int,
        nargs='+',
        default=None,
        help="Specific layers to expand (default: all layers). Example: --ffn_layers_to_expand 0 1 2 3"
    )

    # Convenience options to select first N or first fraction of layers for FFN expansion
    parser.add_argument(
        "--ffn_expand_first_n_layers",
        type=int,
        default=None,
        help="Convenience option: expand FFN in the first N transformer layers (overrides if --ffn_layers_to_expand not provided)."
    )
    parser.add_argument(
        "--ffn_expand_first_fraction",
        type=float,
        default=None,
        help="Convenience option: expand FFN in the first X fraction of layers (0-1]. Example: 0.75 expands the first 75% of layers."
    )
    parser.add_argument(
        "--use_orthogonal_init",
        action="store_true",
        help="Initialize new FFN weights to be orthogonal to original weights"
    )
    parser.add_argument(
        "--use_orthogonal_regularization",
        action="store_true",
        help="Add regularization to maintain orthogonality between new and original FFN weights during training"
    )
    parser.add_argument(
        "--orthogonal_reg_lambda",
        type=float,
        default=1.0,
        help="Orthogonal regularization strength (higher = stronger enforcement of orthogonality)"
    )
    parser.add_argument(
        "--ffn_expansion_mode",
        type=str,
        default="parallel",
        choices=["parallel", "hidden"],
        help="FFN expansion mode: 'parallel' (ConcatenatedFFN) or 'hidden' (true hidden-dim widening)"
    )

    # Explicit trainable parameter groups
    parser.add_argument(
        "--trainable_parameter_groups",
        type=str,
        nargs='+',
        default=None,
        help="Explicit list of parameter groups to train when using full fine-tuning. Choices include: qkv, q_proj, k_proj, v_proj, gate_proj, up_proj, down_proj, new_ffn, base_ffn, lm_head, embeddings, attention_output, other"
    )

    # Mitigation strategies
    parser.add_argument(
        "--use_ewc",
        action="store_true",
        help="Use Elastic Weight Consolidation (EWC) to prevent catastrophic forgetting"
    )

    # TriviaQA validation
    parser.add_argument(
        "--validate_triviaqa",
        action="store_true",
        help="Validate the model on TriviaQA test set with few-shot learning after training"
    )
    parser.add_argument(
        "--triviaqa_few_shot_examples",
        type=int,
        default=5,
        help="Number of few-shot examples to use for TriviaQA validation (default: 5). Ignored if --triviaqa_no_few_shot."
    )
    parser.add_argument(
        "--triviaqa_no_few_shot",
        action="store_true",
        help="Evaluate TriviaQA without few-shot (prompt: Q: ... A: only)."
    )
    parser.add_argument(
        "--triviaqa_every_epoch",
        action="store_true",
        help="Run TriviaQA validation every epoch instead of only at the end"
    )
    parser.add_argument(
        "--triviaqa_eval_every_n_epochs",
        type=int,
        default=None,
        metavar="Y",
        help="Run TriviaQA on test/validation set every Y epochs (and log to wandb)."
    )
    parser.add_argument(
        "--triviaqa_train_sample_eval_every_n_epochs",
        type=int,
        default=None,
        metavar="X",
        help="Every X epochs evaluate on a random sample of the TriviaQA training set (independent of test-set eval)."
    )
    parser.add_argument(
        "--triviaqa_train_sample_size",
        type=int,
        default=1000,
        metavar="N",
        help="Number of TriviaQA train examples to sample for train-sample eval (default: 1000)."
    )
    parser.add_argument(
        "--triviaqa_eval_size",
        type=int,
        default=None,
        help="Max number of TriviaQA validation examples to evaluate. Omit to use the full validation set (recommended for final eval). Use e.g. 3000 for faster periodic evals."
    )
    parser.add_argument(
        "--triviaqa_eval_all",
        action="store_true",
        help="Evaluate on the full TriviaQA validation set (ignores --triviaqa_eval_size). Same as omitting --triviaqa_eval_size."
    )
    parser.add_argument(
        "--triviaqa_training_size",
        type=int,
        default=0,
        help="Number of TriviaQA train examples to add to the training set (X). Unclassified; mixed with Y relation samples. Eval: use --validate_triviaqa for TriviaQA test + dev set for relations. E.g. X=5000 TriviaQA + Y=4000 relations (0.5 known_ratio) + validate on both."
    )
    parser.add_argument(
        "--triviaqa_only",
        action="store_true",
        help=(
            "Train and evaluate ONLY on TriviaQA — skip EntityQuestions loading, classification, "
            "and known/unknown/held-out partitioning. Useful for testing whether self-distillation "
            "prevents degradation on a different SFT dataset. "
            "Requires --triviaqa_training_size N for the train size; --classified_dataset becomes optional. "
            "Auto-enables --validate_triviaqa; pair with --triviaqa_every_epoch or --triviaqa_eval_every_n_epochs "
            "for per-epoch curves."
        ),
    )
    parser.add_argument(
        "--train_on_alpaca",
        action="store_true",
        help=(
            "Train on tatsu-lab/alpaca; validate on the EntityQuestions held-out (dev) split. "
            "Use --alpaca_training_size to set total train size and --alpaca_highly_known_ratio "
            "to mix in HighlyKnown EQ samples from the classified parquet. "
            "Requires --classified_dataset for the held-out eval and (if ratio > 0) for HighlyKnown sampling."
        ),
    )
    parser.add_argument(
        "--alpaca_training_size",
        type=int,
        default=0,
        help="Total training-set size when --train_on_alpaca is set. Split between Alpaca and HighlyKnown by --alpaca_highly_known_ratio.",
    )
    parser.add_argument(
        "--alpaca_highly_known_ratio",
        type=float,
        default=0.0,
        help=(
            "Fraction of the Alpaca-mode training set that should be HighlyKnown EntityQuestions samples "
            "(rest is Alpaca). 0.0 = pure Alpaca; 0.5 = half HighlyKnown; 1.0 = pure HighlyKnown. "
            "HighlyKnown samples are filtered by --allowed_relations_known (else --allowed_relations)."
        ),
    )
    parser.add_argument(
        "--alpaca_eval_size",
        type=int,
        default=0,
        help=(
            "Cap on the per-epoch Alpaca-train eval subset. 0 (default) = evaluate ALL Alpaca train "
            "samples each epoch. Set to N>0 to subsample for faster eval."
        ),
    )
    parser.add_argument(
        "--alpaca_eval_max_new_tokens",
        type=int,
        default=256,
        help=(
            "Max new tokens generated per example when evaluating the Alpaca subset. "
            "Default 256 (vs the EQ short-answer default of 20) so free-form instruction "
            "responses aren't truncated mid-sentence."
        ),
    )
    parser.add_argument(
        "--alpaca_eval_prompt_max_length",
        type=int,
        default=512,
        help=(
            "Max tokenized prompt length when evaluating the Alpaca subset. "
            "Default 512 (vs the EQ default of 256) so long instruction + input prompts "
            "aren't clipped."
        ),
    )
    parser.add_argument(
        "--train_on_triviaqa",
        action="store_true",
        help=(
            "Train on TriviaQA with EntityQuestions held-out eval (mirror of --train_on_alpaca). "
            "Distinct from --triviaqa_only: this mode keeps the EQ held-out for forgetting curves "
            "and supports --triviaqa_highly_known_ratio for an HK mixin. "
            "Uses --triviaqa_training_size for total train size."
        ),
    )
    parser.add_argument(
        "--triviaqa_highly_known_ratio",
        type=float,
        default=0.0,
        help=(
            "Fraction of the TriviaQA-mode training set that should be HighlyKnown EQ samples "
            "(rest is TriviaQA). 0.0 = pure TriviaQA; 0.5 = half HighlyKnown. "
            "HighlyKnown samples are filtered by --allowed_relations_known (else --allowed_relations)."
        ),
    )
    parser.add_argument(
        "--triviaqa_dataset_eval_size",
        type=int,
        default=0,
        help=(
            "Cap on the per-epoch TriviaQA-train eval subset when --train_on_triviaqa is set. "
            "0 (default) = evaluate ALL TriviaQA train samples each epoch. Set N>0 to subsample."
        ),
    )
    # Alpaca-EQ mode: train on Alpaca-style rows from a SliCK-classified parquet, evaluate
    # in BOTH alpaca and EQ-short-answer formats across held-out / known / unknown slices.
    parser.add_argument(
        "--train_on_alpaca_eq",
        action="store_true",
        help=(
            "Train on a SliCK-classified Alpaca-EQ parquet (output of slick_classify_alpaca_eq_qa.sh). "
            "Splits the factual rows into held-out + known + unknown via --alpaca_eq_*_size flags; "
            "non-factual rows are a separate bucket. Training uses Alpaca format. Per-epoch eval "
            "runs both Alpaca-format and EQ-short-answer evaluations on each slice."
        ),
    )
    parser.add_argument(
        "--alpaca_eq_parquet", type=str, default=None,
        help="Path to SliCK-classified Alpaca-EQ parquet. Required when --train_on_alpaca_eq is set.",
    )
    parser.add_argument(
        "--alpaca_eq_category_col", type=str, default=None,
        help="SliCK category column name. Defaults to auto-detect (first 'category_*' column).",
    )
    parser.add_argument(
        "--alpaca_eq_held_out_size", type=int, default=500,
        help="Number of factual rows carved out as held-out (eval only, never trained on).",
    )
    parser.add_argument(
        "--alpaca_eq_known_size", type=int, default=-1,
        help=(
            "Training rows drawn from the known (HK/MK/WK) factual pool. "
            "-1 (default) = use the entire pool. 0 = exclude. N>0 = cap at N."
        ),
    )
    parser.add_argument(
        "--alpaca_eq_unknown_size", type=int, default=-1,
        help=(
            "Training rows drawn from the unknown (SliCK Unknown) factual pool. "
            "-1 (default) = use the entire pool. 0 = exclude. N>0 = cap at N."
        ),
    )
    parser.add_argument(
        "--alpaca_eq_nonfactual_size", type=int, default=-1,
        help=(
            "Training rows drawn from non-factual Alpaca rows. "
            "-1 (default) = use the entire pool. 0 = exclude. N>0 = cap at N."
        ),
    )
    parser.add_argument(
        "--alpaca_eq_train_eq_size", type=int, default=0,
        help=(
            "Number of EQ-style {eq_question, eq_answer} pairs to add to training, "
            "sampled from HighlyKnown rows (excluding held-out). 0 (default) = no EQ mixin. "
            "Useful for teaching the model the short-answer format on facts it already knows."
        ),
    )
    parser.add_argument(
        "--alpaca_eq_eval_per_slice_max", type=int, default=0,
        help=(
            "Cap on per-epoch EQ-format eval examples per slice (held_out/train_known/train_unknown). "
            "0 (default) = no cap (short-answer EQ eval is fast). Use --alpaca_eq_alpaca_eval_per_slice_max "
            "for the Alpaca-format cap."
        ),
    )
    parser.add_argument(
        "--alpaca_eq_alpaca_eval_per_slice_max", type=int, default=200,
        help=(
            "Cap on per-epoch Alpaca-format eval examples per slice. Default 200 "
            "(Alpaca eval is slow — long generation × long prompt — so this is sampled by default). "
            "0 = no cap (will be very slow for large slices)."
        ),
    )
    parser.add_argument(
        "--alpaca_eq_seed", type=int, default=42,
        help=(
            "Seed for held-out carve + train_known/train_unknown/train_eq sampling + eval subsampling. "
            "Default 42 — kept fixed so baseline vs self-distill compare on the same held-out. "
            "Change to run the same condition on a different split for multi-seed averaging."
        ),
    )
    parser.add_argument(
        "--alpaca_eq_eval_max_new_tokens", type=int, default=256,
        help="Max new tokens for Alpaca-format eval generation (default 256, matches --alpaca_eval_max_new_tokens).",
    )
    parser.add_argument(
        "--alpaca_eq_eval_prompt_max_length", type=int, default=512,
        help="Max tokenized prompt length for Alpaca-format eval (default 512).",
    )
    parser.add_argument(
        "--train_on_statements",
        action="store_true",
        help="Train on statements instead of questions (SFT on statements rather than Q&A format)"
    )
    parser.add_argument(
        "--train_on_answer_only",
        action="store_true",
        help="Mask question tokens in labels so loss is computed only on the answer (as in the paper)"
    )
    parser.add_argument(
        "--use_paraphrases",
        action="store_true",
        help="Include paraphrases in training when training on statements"
    )
    parser.add_argument(
        "--few_shot_eval",
        action="store_true",
        help="Use few-shot learning for train/dev set evaluation (instead of direct evaluation)"
    )
    parser.add_argument(
        "--few_shot_eval_batch_size",
        type=int,
        default=32,
        help="Batch size for few-shot evaluation generation (default: 32)"
    )
    parser.add_argument(
        "--few_shot_max_new_tokens",
        type=int,
        default=16,
        help="Max new tokens to generate per answer during few-shot eval (default: 16)"
    )
    parser.add_argument(
        "--filter_unknown_from_validation",
        action="store_true",
        help="Filter out Unknown classified samples from validation set (keeps only HighlyKnown, MaybeKnown, WeaklyKnown)"
    )
    parser.add_argument(
        "--eval_per_relation",
        action="store_true",
        help="Evaluate and report to wandb accuracy per relation on the held-out (dev/test) set. Logs eval/relation/<REL>/accuracy and eval/relation/<REL>/count."
    )
    parser.add_argument(
        "--eval_per_relation_highly_known_only",
        action="store_true",
        help="When used with --eval_per_relation, restrict per-relation held-out eval to HighlyKnown examples only (P17/P176 HighlyKnown dev separately)."
    )
    parser.add_argument(
        "--eval_exact_match",
        action="store_true",
        help="Evaluate using strict exact match only (case-insensitive), matching the paper's EM metric. "
             "By default a lenient starts-with check is also applied."
    )
    parser.add_argument(
        "--eval_fuzzy_threshold",
        type=float,
        default=0.95,
        help=(
            "Fuzzy match threshold (difflib SequenceMatcher ratio, 0-1). "
            "When >0, an answer counts as correct if the punctuation-normalized similarity to "
            "the expected answer is >= this value (e.g. 'Paris Saint-Germain F.C.' ≈ 'Paris Saint-Germain FC'). "
            "Default 0.95. Set 0 to disable. Ignored when --eval_exact_match is set."
        ),
    )
    # AlpacaEval LLM-as-judge
    parser.add_argument(
        "--run_alpaca_eval", action="store_true",
        help=(
            "Run AlpacaEval (win-rate vs reference outputs) at the end of training, judged by "
            "an LLM via TogetherAI. Reads the judge API key from the TOGETHER_API_KEY env var."
        ),
    )
    parser.add_argument(
        "--alpaca_eval_n_instructions", type=int, default=0,
        help="Number of AlpacaEval instructions to evaluate. 0 (default) = full set (805).",
    )
    parser.add_argument(
        "--alpaca_eval_every_n_epochs", type=int, default=0,
        help=(
            "Also run AlpacaEval every N epochs during training (in addition to end-of-training). "
            "0 (default) = only at the end. Each run hits the TogetherAI API, so use sparingly."
        ),
    )
    parser.add_argument(
        "--no_initial_alpaca_eval", action="store_true",
        help=(
            "Skip the pre-training (initial) AlpacaEval baseline. "
            "By default, --run_alpaca_eval also evaluates the model BEFORE training so the "
            "win-rate trajectory has a baseline anchor. Use this flag to opt out."
        ),
    )
    parser.add_argument(
        "--alpaca_eval_judge_model", type=str,
        default="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        help="TogetherAI model used as the AlpacaEval judge (default: Llama-3.3-70B-Turbo).",
    )
    parser.add_argument(
        "--grad_amp_factor",
        type=float,
        default=1.0,
        help="Multiply loss by this factor before backward to amplify the gradient signal. "
             "Default 1.0 (no amplification). The logged loss is always the un-scaled value."
    )
    parser.add_argument(
        "--augment_answers",
        action="store_true",
        help="Expand training answer targets: 'France' becomes 'France. The answer is France.' "
             "Eval still checks for the original short answer within generated text."
    )
    parser.add_argument(
        "--augment_answers_relational",
        action="store_true",
        help="Expand training answer targets using relation-specific statement templates. "
             "E.g. for P17: 'France. Paris is in France.' "
             "Mutually exclusive with --augment_answers (relational takes priority). "
             "Eval still checks for the original short answer within generated text."
    )
    parser.add_argument(
        "--include_maybe_known_in_known",
        action="store_true",
        help="Include MaybeKnown samples in the known training set (default: only HighlyKnown)"
    )
    parser.add_argument(
        "--use_l2sp",
        action="store_true",
        help="Use L2-SP regularization on original (non-expanded) parameters"
    )
    parser.add_argument(
        "--l2sp_lambda",
        type=float,
        default=1e-2,
        help="L2-SP regularization strength (higher = stronger regularization)"
    )
    parser.add_argument(
        "--l2sp_snapshot_epoch",
        type=int,
        default=None,
        help=(
            "Epoch (1-based) at which to take the L2-SP anchor snapshot. "
            "When set, no regularization is applied before this epoch; afterwards the model is "
            "regularized toward its parameters at the end of this epoch (snapshot mode). "
            "When omitted (default), the anchor is the initial model and regularization runs from epoch 1."
        )
    )
    parser.add_argument(
        "--freeze_non_new_after_epochs",
        type=int,
        default=None,
        help="After N epochs, freeze all non-new parameters and continue training only new ones"
    )
    parser.add_argument(
        "--ewc_lambda",
        type=float,
        default=1000.0,
        help="EWC regularization strength (higher = stronger regularization)"
    )
    parser.add_argument(
        "--ewc_fisher_samples",
        type=int,
        default=100,
        help="Number of samples for computing Fisher information in EWC"
    )
    parser.add_argument(
        "--ewc_no_samples",
        action="store_true",
        help="Use parameter magnitude instead of Fisher information for EWC (no samples needed)"
    )
    parser.add_argument(
        "--ewc_fisher_source",
        type=str,
        default="random",
        choices=["random", "test_split"],
        help=(
            "Source of samples for the Fisher Information Matrix. "
            "'random' (default): uniform-random token inputs with model-sampled pseudo-targets (original behavior). "
            "'test_split': empirical Fisher on dataset/test/{P*}.test.json filtered by --ewc_fisher_relations, "
            "using gold answers with answer-only loss (disjoint from dev/held-out, no leakage)."
        ),
    )
    parser.add_argument(
        "--ewc_fisher_relations",
        type=str,
        default=None,
        help=(
            "Comma-separated relations to filter the test_split FIM pool by "
            "(e.g. 'P17,P176'). Only used when --ewc_fisher_source=test_split. "
            "Default: fall back to --allowed_relations_eval, then --allowed_relations."
        ),
    )
    parser.add_argument(
        "--ewc_fisher_max_length",
        type=int,
        default=256,
        help="Max tokenized sequence length for test_split FIM examples (default: 256, matches training).",
    )
    parser.add_argument(
        "--ewc_fisher_categories",
        type=str,
        default=None,
        help=(
            "Comma-separated SliCK categories to keep when sampling the test pool for FIM "
            "(e.g. 'HighlyKnown' or 'HighlyKnown,MaybeKnown'). "
            "Requires --ewc_fisher_source=test_split and a classified parquet whose test rows have the model's category column. "
            "Default: no category filter."
        ),
    )
    parser.add_argument(
        "--ewc_fisher_normalize",
        type=str,
        default="none",
        choices=["none", "per_tensor", "global"],
        help=(
            "Normalize the Fisher Information Matrix before applying lambda. "
            "'none' (default): raw empirical Fisher — magnitudes can be dominated by a few tensors (e.g. embeddings, lm_head). "
            "'per_tensor': divide each param's Fisher by its own max (each tensor's ceiling becomes 1.0; lambda then weights tensors uniformly). "
            "'global': divide all tensors by the global max (preserves relative scale across tensors; ceiling 1.0). "
            "Use this when lambda has little visible effect because Fisher mass is concentrated in a few params."
        ),
    )
    parser.add_argument(
        "--use_behavior_regularization",
        action="store_true",
        help="Use Behavior Regularization to maintain original model behavior"
    )
    parser.add_argument(
        "--behavior_reg_lambda",
        type=float,
        default=1.0,
        help="Behavior regularization strength (higher = stronger regularization)"
    )
    parser.add_argument(
        "--behavior_reg_temperature",
        type=float,
        default=1.0,
        help="Temperature for behavior matching in behavior regularization"
    )

    # Memory Aware Synapses (MAS)
    parser.add_argument(
        "--use_mas",
        action="store_true",
        help="Use Memory Aware Synapses (MAS) for continual learning"
    )
    parser.add_argument(
        "--mas_lambda",
        type=float,
        default=1.0,
        help="MAS regularization strength (higher = stronger regularization)"
    )
    parser.add_argument(
        "--mas_importance_decay",
        type=float,
        default=1.0,
        help="MAS importance decay factor (1.0 = no decay, <1.0 = exponential decay)"
    )

    # Self-distillation (snapshot teacher)
    parser.add_argument(
        "--use_self_distill",
        action="store_true",
        help="Enable self-distillation using a snapshot teacher model"
    )
    parser.add_argument(
        "--self_distill_snapshot_epoch",
        type=int,
        default=None,
        help="Epoch (1-based) to snapshot the teacher model for self-distillation"
    )
    parser.add_argument(
        "--self_distill_lambda",
        type=float,
        default=0.0,
        help="Weight for self-distillation KL loss"
    )
    parser.add_argument(
        "--self_distill_temperature",
        type=float,
        default=1.0,
        help="Temperature for self-distillation soft targets"
    )
    parser.add_argument(
        "--self_distill_cache_logits",
        action="store_true",
        help="Cache teacher logits at snapshot epoch and reuse cached logits thereafter"
    )
    parser.add_argument(
        "--self_distill_cache_topk",
        type=float,
        default=1.0,
        help=(
            "Fraction of vocabulary to use for top-k self-distillation. "
            "0.0 = disabled (no KL loss). "
            "(0.0, 1.0) = sparse top-k (e.g. 0.1 = 10%% of vocab). "
            "1.0 (default) = full vocab = regular self-distillation (dense path). "
            "Values >1 are treated as a raw token count (legacy)."
        )
    )
    parser.add_argument(
        "--self_distill_cache_dir",
        type=str,
        default='',
        help="Directory for disk-based top-k logit cache (numpy memmap). "
             "Use this to avoid RAM OOM when topk is large (>~10%% of vocab). "
             "If empty, cache is kept in RAM (original behaviour)."
    )
    parser.add_argument(
        "--self_distill_teacher_on_cpu",
        action="store_true",
        help="Keep the snapshot teacher on CPU during lazy cache fill to save GPU VRAM "
             "(trades VRAM for slower cache-miss forwards on epoch N+1; no effect when using --self_distill_cache_dir)"
    )
    parser.add_argument(
        "--self_distill_random_topk",
        action="store_true",
        help="Sample K random token positions per step instead of top-K by logit value "
             "(ablation: tests whether top-K selection matters vs. any K positions)."
    )
    parser.add_argument(
        "--self_distill_train_known_only_until_snapshot",
        action="store_true",
        help="Train only on known examples until snapshot epoch, then switch to full dataset (known + unknown)"
    )
    parser.add_argument(
        "--expand_ffn_after_self_distill_snapshot",
        action="store_true",
        help="Apply FFN expansion only after self-distill snapshot (use with --use_self_distill and --self_distill_snapshot_epoch; same config as --expand_ffn_layers)"
    )

    # Dynamic neuron pruning with group sparsity regularization
    parser.add_argument(
        "--use_group_sparsity_pruning",
        action="store_true",
        help="Enable group sparsity regularization for dynamic neuron pruning of new FFN neurons"
    )
    parser.add_argument(
        "--group_sparsity_lambda",
        type=float,
        default=1e-4,
        help="Group sparsity regularization strength for neuron pruning (higher = more aggressive pruning)"
    )
    parser.add_argument(
        "--pruning_threshold",
        type=float,
        default=1e-6,
        help="Threshold for considering neurons as pruned based on their group norm"
    )
    parser.add_argument(
        "--pruning_eval_frequency",
        type=int,
        default=100,
        help="How often to evaluate pruning statistics (in training steps)"
    )
    parser.add_argument(
        "--eval_with_original_params",
        action="store_true",
        help="Also evaluate using only original parameters (dropping new FFN parameters)"
    )

    parser.add_argument(
        "--quiet_logging",
        action="store_true",
        help="Reduce logging verbosity to save disk space"
    )

    # Top-k similarity metrics (teacher_metrics style: NTR, Rank-ρ, JSD)
    parser.add_argument(
        "--compute_topk_similarity_metrics",
        action="store_true",
        help="Compute similarity metrics between teacher top-k on HighlyKnown held-out and current model top-k on Unknown (NTR, Spearman ρ, JSD). Requires --eval_with_original_params or loads base model."
    )
    parser.add_argument(
        "--compute_grad_ortho",
        action="store_true",
        help="Compute gradient orthogonality (cosine similarity) between mean gradients on unknown/synthetic "
             "and held-out examples each epoch. Logged as grad_ortho/cos_sim, grad_ortho/norm_unk, "
             "grad_ortho/norm_held. Requires --compute_topk_similarity_metrics (shares the sample init). "
             "Adds ~2x eval overhead (two backward passes over 128 examples)."
    )
    parser.add_argument(
        "--topk_k_fraction",
        type=float,
        default=0.01,
        help="Fraction of vocab for top-k in similarity metrics (default: 0.01 = 1%%)"
    )
    parser.add_argument(
        "--max_eval_unk",
        type=int,
        default=500,
        help="Max Unknown examples for top-k similarity metrics (default: 500)"
    )
    parser.add_argument(
        "--max_eval_held_metrics",
        type=int,
        default=500,
        help="Max HighlyKnown held-out examples for top-k similarity metrics (default: 500)"
    )

    # Representation drift / neighborhood stability
    parser.add_argument(
        "--rep_layer",
        type=int,
        default=-1,
        help="Hidden layer index for representation metrics (-1 = last layer before LM head). Ignored if --rep_layer_fractions is set."
    )
    parser.add_argument(
        "--rep_layer_fractions",
        type=str,
        default="0.25,0.5,0.75",
        help="Comma-separated fractions of depth for representation layers, e.g. 0.25,0.5,0.75 for 1/4, 2/4, 3/4 (e.g. layers 10,20,30 in a 40-layer model). Set to empty to use single --rep_layer instead."
    )
    parser.add_argument(
        "--ns_subsample",
        type=int,
        default=200,
        help="Number of held-out examples to subsample for Neighborhood Stability (default: 200)"
    )
    parser.add_argument(
        "--rep_batch_size",
        type=int,
        default=16,
        help="Batch size for collecting hidden states (default: 16)"
    )
    parser.add_argument(
        "--rep_rd_ref_epoch0",
        action="store_true",
        help="Anchor RD/NS reference to the epoch-0 base model even in self-distill runs (instead of the teacher snapshot). Makes rep/rd comparable across SFT and self-distill runs."
    )

    return parser.parse_args()

def _parse_rep_layer_fractions(s: Optional[str]) -> Optional[List[float]]:
    """Parse --rep_layer_fractions string (e.g. '0.25,0.5,0.75') into list of floats. Returns None if empty or 'none'."""
    if s is None or not str(s).strip() or str(s).strip().lower() == "none":
        return None
    out = []
    for part in str(s).replace(" ", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(float(part))
        except ValueError:
            continue
    return out if out else None
