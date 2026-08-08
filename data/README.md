# Data

## Committed

`entityquestions/` — the [EntityQuestions](https://github.com/princeton-nlp/EntityQuestions)
dataset (Sciavolino et al., EMNLP 2021), 24 Wikidata relations with
`train` / `dev` / `test` splits, plus the `one-off/` probe sets used for the
overlap and bucket analyses.

```
entityquestions/
├── train/P19.train.json …          24 relations
├── dev/P19.dev.json …
├── test/P19.test.json …
└── one-off/
    ├── no-overlap/                 train/dev/test with no subject overlap
    ├── nq-seen-buckets/            bucketed by frequency in Natural Questions
    ├── common-random-buckets/      frequency-matched random controls
    └── similar/
```

## Not committed — regenerate these

Everything below is derived and can be large (hundreds of MB to tens of GB), so
it is gitignored. Each entry names the command that produces it.

| Path | What it is | How to produce it |
|---|---|---|
| `categorized/*.parquet` | EntityQuestions with a SliCK category per example, for a given base model | `scripts/run_slick_categorization.py --dataset_path data/entityquestions --output_dir data/categorized --model_name <MODEL> --num_samples 20` |
| `categorized/slick_categorized_alpaca_eq_qa_*.parquet` | Alpaca instructions mixed with EntityQuestions QA, SliCK-categorised | `sbatch scripts/slurm/run_slick_alpaca_eq.sh` |
| `categorized/synthetic_p17_*.parquet` | synthetic `P17` sets crossing token-mix / UUID places with real / token-mix / UUID countries — the controls that separate "new entity" from "new fact" | `scripts/generate_synthetic_p17.py --places {token_mix,uuid} --countries {real,token_mix,uuid}` |
| `categorized/synthetic_p17_tokenmix{1,2}noise_*.parquet` | token-mix names with `k` tokens swapped for UUID-style tokens — the dose-response conditions between token-mix and UUID | `scripts/generate_synthetic_p17_noise.py --noise_count {1,2}` |
| `*.npz` hidden-state caches | cached answer hidden states for the layer-similarity analysis | written by `analysis/semantic_similarity.py` into its `--output_dir` |
| `slick_cache_*.json` | resumable per-model categorisation cache | written automatically during categorisation |

Categorisation is the expensive step — it runs the base model over every
example with `--num_samples` sampled generations. Budget accordingly, and note
that the cache makes an interrupted run resumable.

## Category definitions

| Category | `P_Correct` | Used as |
|---|---|---|
| `HighlyKnown` | `= 1` under greedy decoding | known facts |
| `MaybeKnown` | `0 < P_Correct < 1` under greedy decoding | optional, via `--include_maybe_known_in_known` |
| `WeaklyKnown` | greedy never correct, sampling sometimes | excluded from the main experiments |
| `Unknown` | never correct | unknown facts |

The main experiments deliberately use only the two extremes — `HighlyKnown` as
known and `Unknown` as unknown — so the mixture is unambiguous.
