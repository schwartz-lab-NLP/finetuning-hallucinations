# Run configurations

Invocations from the experimental log behind the paper, grouped by what they
test. Weights & Biases flags and output directories have been stripped — add
`--use_wandb --wandb_project ... --wandb_entity ...` and an `--output_dir` of
your own. Dataset paths assume the layout described in
[`data/README.md`](../data/README.md).

**Read these as records of what was run, not as the paper's specification.**
Two caveats matter:

- **Not every run here is reported in the paper.** The log includes exploratory
  runs on models the paper does not report (Qwen3-4B, Qwen3-4B-Base,
  Qwen2-1.5B). The paper reports Qwen2.5-1.5B, Qwen2.5-7B and Llama-3.1-8B.
- **Hyperparameters vary across the log.** The paper's EntityQuestions setting
  is learning rate 5e-5, with self-distillation defaults λ=1, τ=0.5 and teacher
  snapshot at epoch 1. Several runs below use other values (τ=2, lr 1e-5)
  because they predate or probe around those settings. Where a run here
  disagrees with the paper, the paper is the specification — start from the
  main [README](../README.md), which lists the reported settings.

The relation set also differs by model: SliCK categorisation is per-model, and
the ≥30% `HighlyKnown` inclusion threshold selects `P17,P36,P407,P495` for
Qwen2.5-1.5B but a different set for Llama-3.1-8B.

These are not a test suite; treat the sizes and epoch counts as the values used
rather than as recommendations for a different model or dataset.

## Downstream capability

Checking that the mitigations do not cost general ability.

### `qwen2.5-1.5B-alpaca-eq-validation-AlpacaEval-answerOnly200-noEQTraining-3e-5-attentionOnly`

```bash
python scripts/run_experiment.py \
    --model_name Qwen/Qwen2.5-1.5B \
    --alpaca_eq_alpaca_eval_per_slice_max 20 \
    --alpaca_eq_eval_per_slice_max 0 \
    --alpaca_eq_held_out_size 1000 \
    --alpaca_eq_parquet "$DATA_DIR/categorized/slick_categorized_alpaca_eq_qa_merged_qwen1.5B_8700.parquet" \
    --alpaca_eq_train_eq_size 0 \
    --alpaca_eval_every_n_epochs 1 \
    --alpaca_eval_n_instructions 200 \
    --batch_size 16 \
    --epochs 5 \
    --expand_without_freezing \
    --learning_rate 3e-5 \
    --no_lora \
    --run_alpaca_eval \
    --train_on_alpaca_eq \
    --train_on_answer_only \
    --trainable_parameter_groups q_proj k_proj v_proj attention_output
```

### `qwen2.5-1.5B-100k-TriviaQA0.95-self-distill`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations_eval P17,P36,P407,P495 \
    --allowed_relations_known P17,P36,P407,P495 \
    --batch_size 16 \
    --epochs 50 \
    --eval_size all \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --learning_rate 5e-5 \
    --no_lora \
    --self_distill_lambda 1 \
    --self_distill_snapshot_epoch 1 \
    --self_distill_temperature 0.5 \
    --train_on_triviaqa \
    --triviaqa_dataset_eval_size 1000 \
    --triviaqa_highly_known_ratio 0.01 \
    --triviaqa_training_size 100000 \
    --use_self_distill
```

### `qwen2.5-1.5B-8k-preprocessed-5e-5-TriviaQA-downstreamTest`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations "P17,P36,P407,P495" \
    --batch_size 128 \
    --epochs 100 \
    --eval_batch_size 2048 \
    --eval_size all \
    --known_ratio 1 \
    --learning_rate 5e-5 \
    --no_lora \
    --per_step_batch_size 16 \
    --training_size 4000 \
    --triviaqa_eval_every_n_epochs 1 \
    --triviaqa_train_sample_eval_every_n_epochs 1 \
    --triviaqa_train_sample_size 1000 \
    --triviaqa_training_size 20000 \
    --validate_triviaqa
```

## Synthetic controls

Token-mixed and UUID entities separate "new entity" from "new fact".

### `qwen2.5-1.5B-5e-5-self-distill-with-sim-matrics-10ksynth-semantics-rd-vs-0`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations P17,P176 \
    --allowed_relations_eval P17 \
    --batch_size 256 \
    --compute_grad_ortho \
    --compute_topk_similarity_metrics \
    --epochs 100 \
    --eval_batch_size 512 \
    --eval_per_relation \
    --eval_per_relation_highly_known_only \
    --eval_size 10000 \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --known_ratio 1 \
    --learning_rate 5e-5 \
    --no_lora \
    --ns_subsample 500 \
    --per_step_batch_size 64 \
    --rep_layer_fractions 0.25,0.5,0.75 \
    --rep_rd_ref_epoch0 \
    --self_distill_lambda 5 \
    --self_distill_snapshot_epoch 2 \
    --self_distill_temperature 2 \
    --synthetic_dataset_path "$DATA_DIR/categorized/synthetic_4x500k/synthetic_p17_tokenmix_places_tokenmix_countries_5mil.parquet" \
    --synthetic_samples_count 10000 \
    --training_size 4000 \
    --use_self_distill
```

### `qwen2.5-1.5B-5e-5-sft-with-sim-matrics-10ksynth-semantics-rebuttal`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations P17,P176 \
    --allowed_relations_eval P17 \
    --batch_size 256 \
    --epochs 100 \
    --eval_batch_size 512 \
    --eval_per_relation \
    --eval_per_relation_highly_known_only \
    --eval_size 10000 \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --known_ratio 1 \
    --learning_rate 5e-5 \
    --no_lora \
    --ns_subsample 500 \
    --per_step_batch_size 64 \
    --synthetic_dataset_path "$DATA_DIR/categorized/synthetic_4x500k/synthetic_p17_tokenmix_places_real_countries_500k.parquet" \
    --synthetic_samples_count 10000 \
    --training_size 4000
```

### `qwen2.5-1.5B-5e-5-sft-with-sim-matrics-10ksynth-2noise`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations P17,P176 \
    --allowed_relations_eval P17 \
    --batch_size 256 \
    --compute_grad_ortho \
    --compute_topk_similarity_metrics \
    --epochs 100 \
    --eval_batch_size 512 \
    --eval_per_relation \
    --eval_per_relation_highly_known_only \
    --eval_size 1000 \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --known_ratio 1 \
    --learning_rate 5e-5 \
    --no_lora \
    --ns_subsample 500 \
    --per_step_batch_size 64 \
    --rep_layer_fractions 0.25,0.5,0.75 \
    --synthetic_dataset_path "$DATA_DIR/categorized/synthetic_4x500k/synthetic_p17_tokenmix2noise_places_real_countries_100k.parquet" \
    --synthetic_samples_count 10000 \
    --training_size 1000
```

### `qwen2.5-1.5B-5e-5-self-distill-with-sim-matrics-10ksynth-semantics`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-7B \
    --allowed_relations P17,P176 \
    --allowed_relations_eval P17 \
    --batch_size 256 \
    --compute_topk_similarity_metrics \
    --epochs 100 \
    --eval_batch_size 512 \
    --eval_per_relation \
    --eval_per_relation_highly_known_only \
    --eval_size 10000 \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --known_ratio 1 \
    --learning_rate 5e-5 \
    --no_lora \
    --per_step_batch_size 64 \
    --self_distill_lambda 2 \
    --self_distill_snapshot_epoch 2 \
    --self_distill_temperature 2 \
    --synthetic_dataset_path "$DATA_DIR/categorized/synthetic_4x500k/synthetic_p17_tokenmix_places_tokenmix_countries_5mil.parquet" \
    --synthetic_samples_count 10000 \
    --training_size 4000 \
    --use_self_distill
```

### `qwen2.5-1.5B-8k-preprocessed-FFNOnly-LWF-5e-5-self-distil-4000-P17-synth10000-test-batchsize`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations "P17" \
    --batch_size 2048 \
    --epochs 100 \
    --eval_size all \
    --known_ratio 0.5 \
    --learning_rate 5e-5 \
    --no_lora \
    --self_distill_lambda 0.2 \
    --self_distill_snapshot_epoch 2 \
    --self_distill_temperature 2 \
    --self_distill_train_known_only_until_snapshot \
    --synthetic_dataset_path "$DATA_DIR/categorized/synthetic_p17_500000.parquet" \
    --synthetic_samples_count 10000 \
    --training_size 4000 \
    --use_self_distill
```

### `tokenmix_tokenmix-synth10000-selfdistill`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations P17,P176 \
    --allowed_relations_eval P17,P176 \
    --batch_size 512 \
    --epochs 100 \
    --eval_batch_size 2048 \
    --eval_per_relation \
    --eval_per_relation_highly_known_only \
    --eval_size all \
    --expand_without_freezing \
    --known_ratio 1 \
    --learning_rate 5e-5 \
    --no_lora \
    --per_step_batch_size 64 \
    --self_distill_cache_topk 1.0 \
    --self_distill_lambda 0.2 \
    --self_distill_snapshot_epoch 4 \
    --self_distill_temperature 2 \
    --self_distill_train_known_only_until_snapshot \
    --synthetic_dataset_path "$DATA_DIR/categorized/synthetic_4x500k/synthetic_p17_tokenmix_places_tokenmix_countries_5mil.parquet" \
    --synthetic_samples_count 10000 \
    --training_size 4000 \
    --use_self_distill
```

### `tokenmix_tokenmix-synth1000000-sft-5e-6-test`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_entityquestions_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations P17,P176 \
    --allowed_relations_eval P17,P176 \
    --batch_size 256 \
    --epochs 130 \
    --eval_batch_size 512 \
    --eval_per_relation \
    --eval_per_relation_highly_known_only \
    --eval_size all \
    --eval_size 10000 \
    --expand_without_freezing \
    --known_ratio 1 \
    --learning_rate 5e-6 \
    --no_lora \
    --per_step_batch_size 64 \
    --synthetic_dataset_path "$DATA_DIR/categorized/synthetic_4x500k/synthetic_p17_tokenmix_places_tokenmix_countries_5mil.parquet" \
    --synthetic_samples_count 1000000 \
    --training_size 4000
```

## FFN expansion

Adding capacity rather than overwriting it.

### `qwen3-4B-expansion-1%-no-freeze-8000-samples-new-init-grads_also`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_entityquestions_all_splits.parquet" \
    --model_name Qwen/Qwen3-4B-Base \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_ffn_layers \
    --expand_without_freezing \
    --ffn_expansion_factor 0.01 \
    --known_ratio 0.5 \
    --learning_rate 1e-5 \
    --no_lora \
    --training_size 8000
```

## Self-distillation

Anchor the student to a snapshot of itself taken before the unknown facts arrive.

### `Qwen2.5-7B-8k-selfdistill-lambda1`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_entityquestions_20sampels_Qwen2.5-7B.parquet" \
    --model_name Qwen/Qwen2.5-7B \
    --allowed_relations P17,P36,P407,P495 \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --known_ratio 0.5 \
    --learning_rate 5e-5 \
    --no_lora \
    --ns_subsample 500 \
    --self_distill_lambda 1 \
    --self_distill_snapshot_epoch 1 \
    --self_distill_temperature 2 \
    --training_size 8000 \
    --use_self_distill
```

### `Llama-3.1-8B-self-distill-25k`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_entityquestions_20sampels_Llama-3.1-8B.parquet" \
    --model_name meta-llama/Llama-3.1-8B \
    --allowed_relations p159,p17,p19,p36,p413,p50,p69 \
    --batch_size 32 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --known_ratio 0.5 \
    --learning_rate 1e-5 \
    --no_lora \
    --ns_subsample 500 \
    --self_distill_lambda 1 \
    --self_distill_snapshot_epoch 1 \
    --self_distill_temperature 0.5 \
    --training_size 25000 \
    --use_self_distill
```

### `qwen2.5-1.5B-8k-selfdistill-lambda1-randomK0.0005-`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations P17,P36,P407,P495 \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --known_ratio 0.5 \
    --learning_rate 5e-5 \
    --no_lora \
    --self_distill_cache_topk 0.0005 \
    --self_distill_lambda 1 \
    --self_distill_random_topk \
    --self_distill_snapshot_epoch 1 \
    --self_distill_temperature 2 \
    --training_size 8000 \
    --use_self_distill
```

## Other regularisers

L2-SP and plain weight decay, as cheaper alternatives.

### `qwen2.5-1.5B-8k-WD50`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations P17,P36,P407,P495 \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --known_ratio 0.5 \
    --learning_rate 5e-5 \
    --no_lora \
    --ns_subsample 500 \
    --training_size 8000 \
    --weight_decay 50.0
```

### `qwen2.5-1.5B-8k-baseline-preprocessed-lr5e-5-l2SP`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations P17,P36,P407,P495 \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --known_ratio 0.5 \
    --l2sp_lambda 1e-2 \
    --l2sp_snapshot_epoch 1 \
    --learning_rate 5e-5 \
    --no_lora \
    --training_size 8000 \
    --use_l2sp
```

## Which parameters get updated

Restricting the update to one parameter group at a time isolates where new facts land.

### `qwen2.5-7B-8k-k-7e-6`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_entityquestions_20sampels_Qwen2.5-7B.parquet" \
    --model_name Qwen/Qwen2.5-7B \
    --allowed_relations P17,P36,P407,P495 \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --filter_unknown_from_validation \
    --known_ratio 0.5 \
    --learning_rate 7e-6 \
    --no_lora \
    --trainable_parameter_groups k_proj \
    --training_size 8000
```

### `qwen2.5-1.5B-8k-Lora-all-rank64-modules-preprocessed-lr5e-5`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations P17,P36,P407,P495 \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --known_ratio 0.5 \
    --learning_rate 5e-5 \
    --lora_rank 64 \
    --lora_target_modules q_proj v_proj k_proj o_proj gate_proj up_proj down_proj \
    --training_size 8000
```

### `qwen2.5-1.5B-8k-k-preprocessed-5e-5`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations P17,P36,P407,P495 \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --known_ratio 0.5 \
    --learning_rate 5e-5 \
    --no_lora \
    --trainable_parameter_groups k_proj \
    --training_size 8000
```

### `Qwen2.5-1.5B-v-lr-1e-5`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations P17,P36,P407,P495 \
    --batch_size 128 \
    --epochs 50 \
    --eval_size all \
    --known_ratio 0.5 \
    --learning_rate 1e-5 \
    --no_lora \
    --trainable_parameter_groups v_proj \
    --training_size 8000
```

### `qwen2.5-1.5B-8k-qkvo-preprocessed`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations "P17,P36,P407,P495" \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --known_ratio 0.5 \
    --learning_rate 1e-5 \
    --no_lora \
    --self_distill_lambda 0.2 \
    --self_distill_snapshot_epoch 2 \
    --self_distill_temperature 2 \
    --self_distill_train_known_only_until_snapshot \
    --trainable_parameter_groups q_proj k_proj v_proj attention_output \
    --training_size 8000 \
    --use_self_distill
```

### `qwen2.5-1.5B-8k-FFNOnly-preprocessed`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations "P17,P36,P407,P495" \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --known_ratio 0.5 \
    --learning_rate 5e-5 \
    --no_lora \
    --trainable_parameter_groups base_ffn \
    --training_size 8000
```

### `qwen2-1.5B-lora-ffn`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_entityquestions_Qwen2.parquet" \
    --model_name Qwen/Qwen2-1.5B \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --known_ratio 0.5 \
    --learning_rate 1e-5 \
    --lora_target_modules gate_proj up_proj down_proj \
    --training_size 8000
```

## Baselines

Standard fine-tuning, the reference point everything else is compared against.

### `qwen3-4B-8k-baseline`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_entityquestions_all_splits.parquet" \
    --model_name "Qwen/Qwen3-4B" \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --known_ratio 0.5 \
    --learning_rate 1e-5 \
    --no_lora \
    --training_size 8000
```

### `qwen2.5-1.5B-16k-baseline-preprocessed`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --model_name Qwen/Qwen2.5-1.5B \
    --allowed_relations "P17,P36,P407,P495" \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --known_ratio 0.5 \
    --learning_rate 1e-5 \
    --no_lora \
    --training_size 16000
```

### `qwen2-1.5B-8k-baseline-validation`

```bash
python scripts/run_experiment.py \
    --classified_dataset "$DATA_DIR/categorized/categorized_entityquestions_Qwen2.parquet" \
    --model_name Qwen/Qwen2-1.5B \
    --batch_size 128 \
    --epochs 100 \
    --eval_size all \
    --expand_without_freezing \
    --known_ratio 0.5 \
    --learning_rate 1e-5 \
    --no_lora \
    --training_size 8000
```
