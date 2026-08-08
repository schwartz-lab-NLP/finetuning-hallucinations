# SliCK categorisation

Splits a QA dataset by what a given base model already knows, following the
SliCK protocol of Gekhman et al., *Does Fine-Tuning LLMs on New Knowledge
Encourage Hallucinations?* (EMNLP 2024). The output is the input to every
fine-tuning experiment in this repository: it is what makes "known" and
"unknown" well-defined for a *specific* model.

## How it works

For each question the model is prompted few-shot with exemplars drawn from the
same Wikidata relation, then asked for the answer `--num_samples` times: once
greedily and the rest with temperature sampling. `P_Correct` is the fraction of
correct greedy answers; sampled answers break the tie for questions the model
never gets right greedily.

| Category | Condition | Role in the experiments |
|---|---|---|
| `HighlyKnown` | correct greedily, always (`P_Correct = 1`) | the *known* facts |
| `MaybeKnown` | correct greedily, sometimes (`0 < P_Correct < 1`) | opt in with `--include_maybe_known_in_known` |
| `WeaklyKnown` | never correct greedily, sometimes when sampled | excluded from the main experiments |
| `Unknown` | never correct, greedily or sampled | the *unknown* facts |

Categorisation is per model — a fact that is `HighlyKnown` for Qwen2-7B may be
`Unknown` for Qwen2-1.5B, which is exactly the point.

## Usage

```bash
python scripts/run_slick_categorization.py \
    --dataset_path data/entityquestions \
    --output_dir data/categorized \
    --model_name Qwen/Qwen2.5-1.5B \
    --num_samples 20
```

On a cluster: `sbatch scripts/slurm/run_slick_categorization.sh`.

### Key arguments

| Argument | Default | Description |
|---|---|---|
| `--models` / `--model_name` | `Qwen/Qwen2.5-1.5B` | HuggingFace model(s) to categorise *for*; accepts more than one |
| `--dataset_path` | `./data/entityquestions` | EntityQuestions root, containing `train/`, `dev/`, `test/` |
| `--output_dir` | `./data/categorized` | where the categorised dataset and cache are written |
| `--file_name` | `categorized_entityquestions_all_splits.parquet` | output parquet name, placed under `--output_dir` |
| `--num_samples` | 5 — **the paper uses 20** | sampled generations per question, on top of greedy |
| `--num_exemplars_per_prompt` | 3 | few-shot exemplars per prompt |
| `--max_examples` | all | cap the number of examples processed |
| `--test_mode` | off | 50 examples, for a quick check |
| `--batch_size` | 32 | inference batch size |
| `--no_cache` | off | ignore and overwrite the resume cache |

The `--num_samples` default is a cheap smoke-test value; pass `--num_samples 20`
to match the paper's protocol of 20 evaluation runs per question.

To categorise an arbitrary parquet rather than the EntityQuestions tree, pass
`--input_parquet` together with the column names
(`--question_col`, `--answer_col`, `--relation_col`, `--skip_col`). This is how
the mixed Alpaca + EntityQuestions set is built; see
`scripts/slurm/run_slick_alpaca_eq.sh`.

`python scripts/run_slick_categorization.py --help` lists everything.

## Output

- `categorized_entityquestions_all_splits.parquet` — one row per example with
  its category, `P_Correct`, the greedy answer and the sampled answers.
  Override the name with `--file_name`. Category columns are model-specific, so
  one file can hold several models' categorisations.
- `slick_cache_<model>_samples<N>_exemplars<M>_run<id>.json` — resume cache. An
  interrupted run picks up where it stopped; delete it or pass `--no_cache` to
  start over.

Feed the parquet to the experiment:

```bash
python scripts/run_experiment.py \
    --classified_dataset data/categorized/categorized_entityquestions_all_splits.parquet \
    --model_name Qwen/Qwen2.5-1.5B
```

## Relations

All 24 EntityQuestions relations are supported. Few-shot exemplars are drawn
from the dataset itself, pooled per relation, so each prompt gets exemplars
from the same relation as the target question; a small hand-written set is used
only as a fallback if the dataset cannot be loaded. Answer-extraction patterns
live in `_RELATION_ENTITY_PATTERNS` in `hallucination/metrics/topk.py`.

The paper's main experiments use `P17`, `P36`, `P407` and `P495` — the
relations whose `HighlyKnown` prevalence exceeds 30% for the base model on the
dev split. The full set:

`P17` country · `P19` place of birth · `P20` place of death · `P26` spouse ·
`P36` capital · `P40` child · `P50` author · `P69` educated at ·
`P106` occupation · `P112` founder · `P127` owner · `P131` located in ·
`P136` genre · `P159` headquarters · `P170` creator · `P175` performer ·
`P176` manufacturer · `P264` record label · `P276` location ·
`P407` language · `P413` position played · `P495` country of origin ·
`P740` formation location · `P800` notable work

## Other files here

`data_preparation.py` builds the derived training sets: the relation splits
(12 relations for training, 7 held out for out-of-distribution testing) and the
per-relation question templates.

`synthetic.py` and `synthetic_noise.py` build the synthetic `P17` controls that
separate "new entity" from "new fact" — token-mix, UUID and token-mix k-noise
keys, crossed with real, token-mix or UUID country values. Run them via
`scripts/generate_synthetic_p17.py` and `scripts/generate_synthetic_p17_noise.py`;
see the main README, section 6.
