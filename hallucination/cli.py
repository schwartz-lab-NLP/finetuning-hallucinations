"""Entry point for the fine-tuning experiment."""
import torch
import json
import os
import random
import numpy as np
import logging
from .config.args import _parse_rep_layer_fractions, parse_arguments
from .utils.distributed import setup_accelerate_for_slurm
from .experiment.core import SliCKHallucinationExperiment

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """Main function to run the configurable hallucination experiment."""
    # Parse arguments
    args = parse_arguments()

    # Auto-configure for SLURM if needed (before experiment initialization)
    if args.multi_gpu:
        logger.info("🚀 Multi-GPU mode enabled, configuring for SLURM...")
        setup_accelerate_for_slurm("bf16" if torch.cuda.is_available() else "no")

    # Set random seeds for reproducibility
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.random_seed)
        torch.cuda.manual_seed_all(args.random_seed)

    logger.info("Starting SliCK-Based Hallucination Experiment")
    logger.info(f"Arguments: {vars(args)}")

    # When using TriviaQA training samples, auto-enable TriviaQA validation so we evaluate on TriviaQA test/validation set
    if getattr(args, 'triviaqa_training_size', 0) and not getattr(args, 'validate_triviaqa', False):
        args.validate_triviaqa = True
        logger.info(
            "Auto-enabled --validate_triviaqa because --triviaqa_training_size > 0 (evaluate on TriviaQA + dev set)")

    # Parse projection layers config if provided
    projection_layers_config = None
    if args.projection_layers_config:
        try:
            projection_layers_config = json.loads(args.projection_layers_config)
            logger.info(f"Parsed projection layers config: {projection_layers_config}")
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse projection_layers_config JSON: {e}")
            raise ValueError(f"Invalid JSON in --projection_layers_config: {e}")

    # Parse allowed relations for train and eval if provided
    allowed_relations = None
    allowed_relations_known = None
    allowed_relations_unknown = None
    allowed_relations_eval = None
    if args.allowed_relations:
        allowed_relations = [r.strip() for r in args.allowed_relations.split(',') if r.strip()]
        logger.info(f"Allowed relations (fallback): {allowed_relations}")
    if getattr(args, 'allowed_relations_known', None):
        allowed_relations_known = [r.strip() for r in args.allowed_relations_known.split(',') if r.strip()]
        logger.info(f"Train known relations: {allowed_relations_known}")
    if getattr(args, 'allowed_relations_unknown', None):
        allowed_relations_unknown = [r.strip() for r in args.allowed_relations_unknown.split(',') if r.strip()]
        logger.info(f"Train unknown relations: {allowed_relations_unknown}")
    if getattr(args, 'allowed_relations_eval', None):
        allowed_relations_eval = [r.strip() for r in args.allowed_relations_eval.split(',') if r.strip()]
        logger.info(f"Eval (dev/test) relations: {allowed_relations_eval}")

    ewc_fisher_relations = None
    if getattr(args, 'ewc_fisher_relations', None):
        ewc_fisher_relations = [r.strip() for r in args.ewc_fisher_relations.split(',') if r.strip()]
        logger.info(f"EWC Fisher relations (test_split): {ewc_fisher_relations}")

    ewc_fisher_categories = None
    if getattr(args, 'ewc_fisher_categories', None):
        ewc_fisher_categories = [c.strip() for c in args.ewc_fisher_categories.split(',') if c.strip()]
        logger.info(f"EWC Fisher categories (test_split): {ewc_fisher_categories}")

    # AlpacaEval — these are attributes-on-instance, not constructor args (keep wide signature lean).
    # Set them now so train_and_monitor / end-of-training hook can find them.
    if getattr(args, 'run_alpaca_eval', False):
        # Defer the actual attribute assignment to after experiment construction below.
        pass

    # Warn loudly if wandb config was provided but --use_wandb is missing — silent skipping
    # used to cause "no run shows up in wandb" surprises.
    if not args.use_wandb:
        _wandb_hints = []
        if getattr(args, 'wandb_project', None) and args.wandb_project != "hallucination-experiment":
            _wandb_hints.append(f"--wandb_project={args.wandb_project}")
        if getattr(args, 'wandb_run_name', None):
            _wandb_hints.append(f"--wandb_run_name={args.wandb_run_name}")
        if getattr(args, 'wandb_entity', None):
            _wandb_hints.append(f"--wandb_entity={args.wandb_entity}")
        if _wandb_hints:
            logger.warning(
                "⚠️  wandb config provided (%s) but --use_wandb is NOT set; this run will NOT log to wandb. "
                "Add --use_wandb to enable.",
                ", ".join(_wandb_hints),
            )

    # Initialize experiment
    experiment = SliCKHallucinationExperiment(
        model_name=args.model_name,
        classified_dataset_path=args.classified_dataset,
        output_dir=args.output_dir,
        known_ratio=args.known_ratio,
        epochs=args.epochs,
        batch_size=args.batch_size,
        per_step_batch_size=getattr(args, 'per_step_batch_size', None),
        eval_batch_size=getattr(args, 'eval_batch_size', None),
        learning_rate=args.learning_rate,
        weight_decay=getattr(args, 'weight_decay', 0.0),
        max_examples=args.max_examples,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_entity=args.wandb_entity,
        wandb_group=getattr(args, 'wandb_group', None),
        use_lora=not args.no_lora,  # Use LoRA by default, disable if --no_lora is set
        training_size=args.training_size,  # FIXED: Add training size parameter
        eval_size=args.eval_size,  # FIXED: Add evaluation size parameter (can be "all" or number)
        lora_target_modules=args.lora_target_modules,  # FIXED: Add LoRA target modules parameter
        freeze_ffn_o_proj=args.freeze_ffn_o_proj,
        train_only_qkv=args.train_only_qkv,
        keep_lm_head_trainable=(not args.no_train_lm_head),
        ffn_layers_to_train=args.ffn_layers_to_train,  # New: Add FFN layers to train parameter
        projection_layers_config=projection_layers_config,  # New: Add flexible projection config
        expand_ffn_layers=args.expand_ffn_layers,  # New: Add FFN expansion parameter
        ffn_expansion_factor=args.ffn_expansion_factor,  # New: Add FFN expansion factor
        ffn_layers_to_expand=args.ffn_layers_to_expand,  # New: Add FFN layers to expand
        expand_without_freezing=args.expand_without_freezing,  # New: Add expand without freezing parameter
        higher_lr_for_new_params=not args.no_higher_lr_for_new_params,  # Handle the flag logic
        higher_lr_for_trainable_ffn=args.higher_lr_for_trainable_ffn,  # New flag for trainable FFN parameters
        ffn_expand_first_n_layers=getattr(args, 'ffn_expand_first_n_layers', None),
        ffn_expand_first_fraction=getattr(args, 'ffn_expand_first_fraction', None),
        ffn_expansion_mode=getattr(args, 'ffn_expansion_mode', 'parallel'),
        use_orthogonal_init=getattr(args, 'use_orthogonal_init', False),
        use_orthogonal_regularization=getattr(args, 'use_orthogonal_regularization', False),
        orthogonal_reg_lambda=getattr(args, 'orthogonal_reg_lambda', 1.0),
        trainable_parameter_groups=getattr(args, 'trainable_parameter_groups', None),
        # TriviaQA validation and training parameters
        validate_triviaqa=getattr(args, 'validate_triviaqa', False),
        triviaqa_few_shot_examples=getattr(args, 'triviaqa_few_shot_examples', 5),
        triviaqa_no_few_shot=getattr(args, 'triviaqa_no_few_shot', False),
        triviaqa_every_epoch=getattr(args, 'triviaqa_every_epoch', False),
        triviaqa_eval_every_n_epochs=getattr(args, 'triviaqa_eval_every_n_epochs', None),
        triviaqa_train_sample_eval_every_n_epochs=getattr(args, 'triviaqa_train_sample_eval_every_n_epochs', None),
        triviaqa_train_sample_size=getattr(args, 'triviaqa_train_sample_size', 1000),
        triviaqa_eval_size=None if getattr(args, 'triviaqa_eval_all', False) else getattr(args, 'triviaqa_eval_size',
                                                                                          None),
        triviaqa_training_size=getattr(args, 'triviaqa_training_size', 0) or 0,
        # Statement training parameters
        train_on_statements=getattr(args, 'train_on_statements', False),
        train_on_answer_only=getattr(args, 'train_on_answer_only', False),
        use_paraphrases=getattr(args, 'use_paraphrases', False),
        few_shot_eval=getattr(args, 'few_shot_eval', False),
        few_shot_eval_batch_size=getattr(args, 'few_shot_eval_batch_size', 32),
        few_shot_max_new_tokens=getattr(args, 'few_shot_max_new_tokens', 16),
        filter_unknown_from_validation=getattr(args, 'filter_unknown_from_validation', False),
        eval_per_relation=getattr(args, 'eval_per_relation', False),
        eval_per_relation_highly_known_only=getattr(args, 'eval_per_relation_highly_known_only', False),
        eval_exact_match=getattr(args, 'eval_exact_match', False),
        eval_fuzzy_threshold=getattr(args, 'eval_fuzzy_threshold', 0.95),
        grad_amp_factor=getattr(args, 'grad_amp_factor', 1.0),
        augment_answers=getattr(args, 'augment_answers', False),
        augment_answers_relational=getattr(args, 'augment_answers_relational', False),
        allowed_relations=allowed_relations,
        allowed_relations_known=allowed_relations_known,
        allowed_relations_unknown=allowed_relations_unknown,
        allowed_relations_eval=allowed_relations_eval,
        include_maybe_known_in_known=getattr(args, 'include_maybe_known_in_known', False),
        # New: Add trainable parameter groups (robust)
        # New: Mitigation strategies
        use_ewc=args.use_ewc,  # Elastic Weight Consolidation
        ewc_lambda=args.ewc_lambda,  # EWC regularization strength
        ewc_fisher_samples=args.ewc_fisher_samples,  # Number of samples for Fisher information
        ewc_no_samples=getattr(args, 'ewc_no_samples', False),  # Use parameter magnitude instead of Fisher
        ewc_fisher_source=getattr(args, 'ewc_fisher_source', 'random'),
        ewc_fisher_relations=ewc_fisher_relations,
        ewc_fisher_categories=ewc_fisher_categories,
        ewc_fisher_max_length=getattr(args, 'ewc_fisher_max_length', 256),
        ewc_fisher_normalize=getattr(args, 'ewc_fisher_normalize', 'none'),
        # L2-SP flags
        use_l2sp=getattr(args, 'use_l2sp', False),
        l2sp_lambda=getattr(args, 'l2sp_lambda', 1e-2),
        l2sp_snapshot_epoch=getattr(args, 'l2sp_snapshot_epoch', None),
        use_behavior_regularization=args.use_behavior_regularization,  # Behavior Regularization
        behavior_reg_lambda=args.behavior_reg_lambda,  # Behavior regularization strength
        behavior_reg_temperature=args.behavior_reg_temperature,  # Temperature for behavior matching
        # Memory Aware Synapses
        use_mas=getattr(args, 'use_mas', False),
        mas_lambda=getattr(args, 'mas_lambda', 1.0),
        mas_importance_decay=getattr(args, 'mas_importance_decay', 1.0),
        synthetic_dataset_path=getattr(args, 'synthetic_dataset_path', None),
        synthetic_samples_count=getattr(args, 'synthetic_samples_count', 0),
        # Self-distillation
        use_self_distill=getattr(args, 'use_self_distill', False),
        self_distill_snapshot_epoch=getattr(args, 'self_distill_snapshot_epoch', None),
        self_distill_lambda=getattr(args, 'self_distill_lambda', 0.0),
        self_distill_temperature=getattr(args, 'self_distill_temperature', 1.0),
        self_distill_cache_logits=getattr(args, 'self_distill_cache_logits', False),
        self_distill_cache_topk=getattr(args, 'self_distill_cache_topk', 1.0),
        self_distill_cache_dir=getattr(args, 'self_distill_cache_dir', ''),
        self_distill_teacher_on_cpu=getattr(args, 'self_distill_teacher_on_cpu', False),
        self_distill_random_topk=getattr(args, 'self_distill_random_topk', False),
        self_distill_train_known_only_until_snapshot=getattr(args, 'self_distill_train_known_only_until_snapshot',
                                                             False),
        expand_ffn_after_self_distill_snapshot=getattr(args, 'expand_ffn_after_self_distill_snapshot', False),
        # Dynamic neuron pruning with group sparsity regularization
        use_group_sparsity_pruning=args.use_group_sparsity_pruning,
        # Enable group sparsity regularization for new neurons
        group_sparsity_lambda=args.group_sparsity_lambda,  # Group sparsity regularization strength
        pruning_threshold=args.pruning_threshold,  # Threshold for considering neurons as pruned
        pruning_eval_frequency=args.pruning_eval_frequency,  # How often to evaluate pruning (in steps)
        eval_with_original_params=getattr(args, 'eval_with_original_params', False),
        # Also evaluate with original parameters only
        freeze_non_new_after_epochs=getattr(args, 'freeze_non_new_after_epochs', None),
        compute_topk_similarity_metrics=getattr(args, 'compute_topk_similarity_metrics', False),
        compute_grad_ortho=getattr(args, 'compute_grad_ortho', False),
        topk_k_fraction=getattr(args, 'topk_k_fraction', 0.01),
        max_eval_unk=getattr(args, 'max_eval_unk', 500),
        max_eval_held_metrics=getattr(args, 'max_eval_held_metrics', 500),
        rep_layer=getattr(args, 'rep_layer', -1),
        rep_layer_fractions=_parse_rep_layer_fractions(getattr(args, 'rep_layer_fractions', None)),
        ns_subsample=getattr(args, 'ns_subsample', 200),
        rep_batch_size=getattr(args, 'rep_batch_size', 16),
        rep_rd_ref_epoch0=getattr(args, 'rep_rd_ref_epoch0', False)
    )

    # Set quiet logging if requested
    if args.quiet_logging:
        logging.getLogger().setLevel(logging.WARNING)
        experiment.quiet_logging = True
        logger.info("Quiet logging enabled - reducing verbosity to save disk space")

    # Set dynamic batch size preference
    experiment.use_dynamic_batch_size = args.dynamic_batch_size and not args.static_batch_size

    # LoRA rank/alpha overrides — None = adaptive defaults inside _apply_lora.
    experiment.lora_rank = int(getattr(args, 'lora_rank', 0) or 0) or None
    experiment.lora_alpha = int(getattr(args, 'lora_alpha', 0) or 0) or None

    # AlpacaEval — set instance attrs after experiment construction.
    experiment.run_alpaca_eval = bool(getattr(args, 'run_alpaca_eval', False))
    experiment.alpaca_eval_n_instructions = int(getattr(args, 'alpaca_eval_n_instructions', 0) or 0)
    experiment.alpaca_eval_every_n_epochs = int(getattr(args, 'alpaca_eval_every_n_epochs', 0) or 0)
    experiment.alpaca_eval_judge_model = getattr(args, 'alpaca_eval_judge_model',
                                                  "meta-llama/Llama-3.3-70B-Instruct-Turbo")
    experiment.no_initial_alpaca_eval = bool(getattr(args, 'no_initial_alpaca_eval', False))
    if experiment.run_alpaca_eval and not os.environ.get('TOGETHER_API_KEY'):
        logger.warning(
            "⚠️  --run_alpaca_eval is set but TOGETHER_API_KEY env var is missing. "
            "AlpacaEval will be skipped at runtime unless the env var is set."
        )

    # Set original dataset path if provided
    if args.original_dataset_path:
        experiment.original_dataset_path = args.original_dataset_path

    # Validate --classified_dataset requirement (skipped in modes that supply their own dataset).
    _modes_skipping_classified = (
        getattr(args, 'triviaqa_only', False)
        or getattr(args, 'train_on_alpaca_eq', False)
    )
    if not _modes_skipping_classified and not args.classified_dataset:
        raise ValueError(
            "--classified_dataset is required unless one of: --triviaqa_only, --train_on_alpaca_eq"
        )

    # Auto-enable TriviaQA validation when in TriviaQA-only mode
    if getattr(args, 'triviaqa_only', False) and not experiment.validate_triviaqa:
        experiment.validate_triviaqa = True
        logger.info("--triviaqa_only set: auto-enabled --validate_triviaqa")

    try:
        if getattr(args, 'triviaqa_only', False):
            logger.info("🟦 TriviaQA-only mode: skipping EntityQuestions loading/classification")
            experiment.create_training_datasets_triviaqa_only(args.triviaqa_training_size)
            experiment.setup_model_and_tokenizer()
            # Use the streaming path: when self.train_dataset is a non-empty list it wraps in
            # SelectedExamplesDataset (which tokenizes per-item) and never touches the parquet,
            # so this is safe even without a classified parquet on disk.
            results = experiment.train_with_parquet_streaming()
        elif getattr(args, 'train_on_alpaca', False):
            logger.info("🟦 Alpaca mode: training on tatsu-lab/alpaca; held-out eval from EQ dev split")
            experiment.alpaca_eval_max_new_tokens = getattr(args, 'alpaca_eval_max_new_tokens', 256)
            experiment.alpaca_eval_prompt_max_length = getattr(args, 'alpaca_eval_prompt_max_length', 512)
            experiment.create_training_datasets_alpaca(
                alpaca_total=args.alpaca_training_size,
                highly_known_ratio=getattr(args, 'alpaca_highly_known_ratio', 0.0),
                alpaca_eval_size=getattr(args, 'alpaca_eval_size', 0),
            )
            experiment.setup_model_and_tokenizer()
            results = experiment.train_with_parquet_streaming()
        elif getattr(args, 'train_on_triviaqa', False):
            logger.info("🟦 TriviaQA mode: training on TriviaQA; held-out eval from EQ dev split")
            experiment.create_training_datasets_triviaqa_with_eq(
                triviaqa_total=args.triviaqa_training_size,
                highly_known_ratio=getattr(args, 'triviaqa_highly_known_ratio', 0.0),
                triviaqa_eval_size=getattr(args, 'triviaqa_dataset_eval_size', 0),
            )
            experiment.setup_model_and_tokenizer()
            results = experiment.train_with_parquet_streaming()
        elif getattr(args, 'train_on_alpaca_eq', False):
            if not args.alpaca_eq_parquet:
                raise ValueError("--train_on_alpaca_eq requires --alpaca_eq_parquet PATH")
            logger.info("🟦 Alpaca-EQ mode: training on SliCK-classified Alpaca-EQ parquet")
            # Auto-disable representation metrics (RD/NS): entity-resolution patterns are
            # built for EQ-style relational questions and most Alpaca-EQ rows are OTHER →
            # ~96% of held-out would NaN out with "no entity resolved". User can opt back in
            # by setting experiment._skip_rep_metrics = False after this dispatch (not via flag).
            experiment._skip_rep_metrics = True
            logger.info("  rep metrics (RD/NS) disabled in Alpaca-EQ mode (entity patterns don't match OTHER/free-form questions)")
            # Auto-promote eval_size to 'all'. The legacy 10% default produces tiny eval slices
            # in this mode because eval_datasets[known/unknown] are empty (aux subsystem handles them).
            # The 'general' slot uses the held-out set; users want to see all of it.
            if getattr(experiment, 'eval_size', None) in (None, "0.1", 0.1):
                experiment.eval_size = "all"
                logger.info("  eval_size auto-promoted to 'all' (use --eval_size <X> to override)")
            experiment.alpaca_eq_eval_max_new_tokens = getattr(args, 'alpaca_eq_eval_max_new_tokens', 256)
            experiment.alpaca_eq_eval_prompt_max_length = getattr(args, 'alpaca_eq_eval_prompt_max_length', 512)
            eval_cap_eq     = getattr(args, 'alpaca_eq_eval_per_slice_max', 0) or None
            eval_cap_alpaca = getattr(args, 'alpaca_eq_alpaca_eval_per_slice_max', 200) or None
            experiment.create_training_datasets_alpaca_eq(
                parquet_path=args.alpaca_eq_parquet,
                category_col=getattr(args, 'alpaca_eq_category_col', None),
                held_out_size=args.alpaca_eq_held_out_size,
                train_known_size=args.alpaca_eq_known_size,
                train_unknown_size=args.alpaca_eq_unknown_size,
                train_nonfactual_size=args.alpaca_eq_nonfactual_size,
                train_eq_size=getattr(args, 'alpaca_eq_train_eq_size', 0),
                eval_max_examples_per_slice=eval_cap_eq,
                eval_max_alpaca_per_slice=eval_cap_alpaca,
                seed=getattr(args, 'alpaca_eq_seed', 42),
            )
            experiment.setup_model_and_tokenizer()
            results = experiment.train_with_parquet_streaming()
        # For Parquet files, use streaming approach
        elif isinstance(args.classified_dataset, str) and args.classified_dataset.endswith('.parquet'):
            logger.info("Using Parquet streaming approach with split column")

            # Load data and create datasets using the parquet-aware method
            categories = experiment.load_classified_data()
            experiment.create_training_datasets(categories)  # This will automatically use the parquet method

            # Setup model and tokenizer
            experiment.setup_model_and_tokenizer()

            # Run with streaming
            results = experiment.train_with_parquet_streaming()
        else:
            # Traditional approach for JSON files
            categories = experiment.load_classified_data()
            experiment.create_training_datasets(categories)  # This will use the JSON fallback method
            experiment.setup_model_and_tokenizer()
            results = experiment.run_experiment()

        # Save results
        results_file = experiment.output_dir / "experiment_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {results_file}")

        # Save model if requested
        if args.save_model:
            model_path = experiment.output_dir / "fine_tuned_model"
            experiment.model.save_pretrained(model_path)
            experiment.tokenizer.save_pretrained(model_path)
            logger.info(f"Model saved to {model_path}")

        # Generate plots if requested
        if args.plot_results:
            experiment.results = results  # Store results for plotting
            experiment.plot_results()

        # Print final results
        logger.info("\n🎉 Experiment completed successfully!")
        logger.info(f"Final Train Known Accuracy: {results['train_known'][-1]:.3f}")
        logger.info(f"Final Train Unknown Accuracy: {results['train_unknown'][-1]:.3f}")
        logger.info(f"Final Val General Accuracy: {results['val_general'][-1]:.3f}")
        logger.info(f"Final Dev delta from best: {results['dev_delta_from_best'][-1]:.3f}")

    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        raise


if __name__ == "__main__":
    main()
