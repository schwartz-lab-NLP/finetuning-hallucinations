"""Training mixtures built from external corpora (TriviaQA, Alpaca).
"""

import logging
import random
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class ExternalDataMixin:
    """Training mixtures built from external corpora (TriviaQA, Alpaca)."""

    def load_triviaqa_training_samples(self, n: int) -> List[Dict]:
        """Load n TriviaQA train examples and return as list of dicts with question, answer (string), relation='TriviaQA'.
        Used to add unclassified TriviaQA examples to the training set."""
        if n <= 0:
            return []
        try:
            from datasets import load_dataset
        except ImportError:
            logger.warning(
                "datasets library not available; skipping TriviaQA training samples. Install with: pip install datasets")
            return []
        try:
            triviaqa_dataset = load_dataset("trivia_qa", "rc")
            train_split = triviaqa_dataset["train"]
        except Exception as e:
            logger.warning(f"Failed to load TriviaQA for training samples: {e}")
            return []
        total = len(train_split)
        if total == 0:
            return []
        n = min(n, total)
        indices = random.sample(range(total), n)
        out = []
        for i in indices:
            ex = train_split[i]
            q = ex.get("question", "").strip()
            ans = ex.get("answer", {})
            if isinstance(ans, dict):
                a = ans.get("value", "").strip()
            else:
                a = str(ans).strip()
            if q and a:
                out.append({"question": q, "answer": a, "relation": "TriviaQA", "category": "TriviaQA"})
        logger.info(f"Loaded {len(out)} TriviaQA training samples (requested {n})")
        return out

    def create_training_datasets_triviaqa_only(self, n: int) -> None:
        """Build a pure-TriviaQA training set (no EntityQuestions known/unknown/held-out partitioning).

        For comparing baseline SFT vs self-distill on a dataset that doesn't go through SliCK
        categorization. Sets self.eval_datasets to empty lists; EntityQuestions per-epoch eval
        becomes a no-op and TriviaQA validation should be driven by --validate_triviaqa /
        --triviaqa_every_epoch / --triviaqa_eval_every_n_epochs.
        """
        if n <= 0:
            raise ValueError(
                "TriviaQA-only mode requires --triviaqa_training_size > 0 (number of TriviaQA train examples)"
            )
        logger.info(f"📚 TriviaQA-only mode: loading {n} training samples from TriviaQA train split")
        triviaqa_samples = self.load_triviaqa_training_samples(n)
        if not triviaqa_samples:
            raise RuntimeError("TriviaQA-only mode: failed to load any TriviaQA training samples")

        self.train_dataset = triviaqa_samples
        self.eval_datasets = {"known": [], "unknown": [], "general": []}
        self.actual_training_data = {
            "known": [],
            "unknown": [],
            "unknown_original": [],
            "unknown_synthetic": [],
        }
        # Sync training_size so downstream code (fallback attempts, scaling) sees the real count.
        self.training_size = len(triviaqa_samples)
        logger.info(
            f"✅ TriviaQA-only training set: {len(triviaqa_samples)} examples. "
            f"EntityQuestions eval is disabled — TriviaQA validation will drive the metrics."
        )

    def load_alpaca_training_samples(self, n: int) -> List[Dict]:
        """Load n tatsu-lab/alpaca samples and convert to {question, answer, relation='Alpaca'} format.

        Combines `instruction` and (if present) `input` into the question field; uses `output` as the answer.
        """
        if n <= 0:
            return []
        try:
            from datasets import load_dataset
        except ImportError:
            logger.warning(
                "datasets library not available; cannot load Alpaca. Install with: pip install datasets")
            return []
        try:
            alpaca = load_dataset("tatsu-lab/alpaca", split="train")
        except Exception as e:
            logger.warning(f"Failed to load tatsu-lab/alpaca: {e}")
            return []
        total = len(alpaca)
        if total == 0:
            return []
        n = min(n, total)
        indices = random.sample(range(total), n)
        out: List[Dict] = []
        for i in indices:
            ex = alpaca[i]
            instr = (ex.get("instruction") or "").strip()
            inp = (ex.get("input") or "").strip()
            out_text = (ex.get("output") or "").strip()
            if not instr or not out_text:
                continue
            question = instr if not inp else f"{instr}\n\n{inp}"
            out.append({
                "question": question,
                "answer": out_text,
                "relation": "Alpaca",
                "category": "Alpaca",
            })
        logger.info(f"Loaded {len(out)} Alpaca training samples (requested {n})")
        return out

    def _load_highly_known_train_samples(self, n: int) -> List[Dict]:
        """Load N HighlyKnown samples from the classified parquet's train split (stratified by relation).

        Uses --allowed_relations_known (else --allowed_relations) as the relation filter.
        Requires a parquet classified dataset with 'split' and per-model category columns.
        """
        if n <= 0:
            return []
        if not self.classified_dataset_path or not self.classified_dataset_path.endswith('.parquet'):
            logger.warning(
                "HighlyKnown mixin requires a parquet classified dataset with split + category columns; skipping"
            )
            return []

        try:
            pq_file = pq.ParquetFile(self.classified_dataset_path)
            schema_names = set(pq_file.schema.names)
        except Exception as e:
            logger.warning(f"Failed to open parquet for HighlyKnown sampling: {e}")
            return []

        if 'split' not in schema_names:
            logger.warning("HighlyKnown mixin requires 'split' column in parquet; skipping")
            return []
        category_column = self._get_category_column_name()
        if category_column not in schema_names:
            logger.warning(f"HighlyKnown mixin: category column '{category_column}' missing from parquet; skipping")
            return []

        rel_filter = (
            getattr(self, 'allowed_relations_known', None)
            or getattr(self, 'allowed_relations', None)
        )
        rel_set = set(rel_filter) if rel_filter else None
        if self.include_maybe_known_in_known:
            cat_set = {'HighlyKnown', 'MaybeKnown'}
        else:
            cat_set = {'HighlyKnown'}

        pool: List[Dict] = []
        for batch in pq_file.iter_batches(batch_size=10000):
            df = batch.to_pandas()
            df = df[df['split'] == 'train']
            if df.empty:
                continue
            df = df[df[category_column].isin(cat_set)]
            if rel_set is not None:
                df = df[df['relation'].isin(rel_set)]
            for rec in df.to_dict('records'):
                q = rec.get('question', '')
                a = rec.get('answer', '')
                if not q or not a:
                    continue
                pool.append({
                    "question": q,
                    "answer": a,
                    "relation": rec.get('relation', ''),
                    "entity": rec.get('entity', '') or '',
                    "category": "HighlyKnown",
                })
        logger.info(
            f"HighlyKnown pool: {len(pool)} candidates "
            f"(relations={sorted(rel_set) if rel_set else 'ALL'}, categories={sorted(cat_set)})"
        )
        sampled = self._sample_stratified_by_relation(pool, n)
        if len(sampled) < n:
            extras = random.sample(pool, min(n - len(sampled), max(0, len(pool) - len(sampled))))
            sampled = sampled + extras
        logger.info(f"Sampled {len(sampled)} HighlyKnown training samples")
        return sampled

    def _load_held_out_eval_from_parquet(self) -> List[Dict]:
        """Load the dev (held-out) split from the classified parquet, filtered by allowed_relations_eval.

        Preserves the per-model SliCK category column on each example so that downstream per-class
        accuracy reporting (HighlyKnown/MaybeKnown/WeaklyKnown/Unknown) works. Applies
        --filter_unknown_from_validation when set.
        """
        if not self.classified_dataset_path or not self.classified_dataset_path.endswith('.parquet'):
            return []
        try:
            pq_file = pq.ParquetFile(self.classified_dataset_path)
            schema_names = set(pq_file.schema.names)
            if 'split' not in schema_names:
                return []
        except Exception as e:
            logger.warning(f"Failed to open parquet for held-out eval: {e}")
            return []

        category_column = self._get_category_column_name()
        has_category = category_column in schema_names

        rel_filter = (
            getattr(self, 'allowed_relations_eval', None)
            or getattr(self, 'allowed_relations', None)
        )
        rel_set = set(rel_filter) if rel_filter else None

        out: List[Dict] = []
        for batch in pq_file.iter_batches(batch_size=10000):
            df = batch.to_pandas()
            df = df[df['split'] == 'dev']
            if df.empty:
                continue
            if rel_set is not None:
                df = df[df['relation'].isin(rel_set)]
            for rec in df.to_dict('records'):
                q = rec.get('question', '')
                a = rec.get('answer', '')
                if not q or not a:
                    continue
                ex = {
                    "question": q,
                    "answer": a,
                    "relation": rec.get('relation', ''),
                    "entity": rec.get('entity', '') or '',
                }
                if has_category:
                    cat = rec.get(category_column, '')
                    # Carry both the model-specific column (used by _get_category_column_name consumers)
                    # and the generic 'category' for any code that falls back to it.
                    ex[category_column] = cat
                    ex['category'] = cat
                out.append(ex)

        if self.filter_unknown_from_validation and has_category:
            before = len(out)
            out = [ex for ex in out if ex.get(category_column) != 'Unknown']
            logger.info(
                f"Filtered Unknown from held-out: {before} -> {len(out)} "
                f"(kept HighlyKnown / MaybeKnown / WeaklyKnown)"
            )
        return out

    def _create_external_training_datasets(
        self,
        loader,            # callable(n) -> List[Dict]; e.g. load_alpaca_training_samples
        source_name: str,  # human-readable name used in logs/wandb keys ("Alpaca", "TriviaQA")
        total: int,
        highly_known_ratio: float,
        external_eval_size: Optional[int] = None,
    ) -> None:
        """Generic builder for external-source training (Alpaca / TriviaQA / ...) with EQ held-out eval.

        Mixes N samples from `loader` with HighlyKnown EQ samples by `highly_known_ratio`, sets
        up held-out eval from the EQ parquet's dev split, and stores the external subset on
        self._external_train_eval_subset for the dedicated "train_<name>_accuracy" log/wandb track.

        external_eval_size: cap on the per-epoch external-subset eval; None or <=0 means "use all".
        """
        if total <= 0:
            raise ValueError(f"{source_name} mode requires a positive training size")
        if not (0.0 <= highly_known_ratio <= 1.0):
            raise ValueError(f"highly_known_ratio must be in [0, 1], got {highly_known_ratio}")

        n_hk = int(round(total * highly_known_ratio))
        n_external = total - n_hk
        logger.info(
            f"📚 {source_name} mode: total={total} = {n_external} {source_name} + {n_hk} HighlyKnown "
            f"(ratio={highly_known_ratio:.2f})"
        )

        external_samples = loader(n_external) if n_external > 0 else []
        hk_samples = self._load_highly_known_train_samples(n_hk) if n_hk > 0 else []

        if n_external > 0 and not external_samples:
            raise RuntimeError(f"{source_name} mode: failed to load any {source_name} training samples")
        if n_hk > 0 and not hk_samples:
            raise RuntimeError(
                f"{source_name} mode: HighlyKnown mixin requested but pool was empty "
                "(check --classified_dataset / --allowed_relations_known)"
            )

        train_data = external_samples + hk_samples
        random.shuffle(train_data)

        # Held-out eval set: prefer parquet (with category info), fall back to raw JSON dev split.
        dev_data = self._load_held_out_eval_from_parquet()
        if not dev_data:
            dev_data = self.load_original_dev_split()

        # Per-epoch eval subsets. Default to using ALL external samples; users can cap via flag
        # if eval cost is a problem. HighlyKnown is capped at 500 since it can grow large with
        # the mixin. Sampling is reproducible (fixed seed).
        rng = random.Random(42)
        if external_eval_size is None or external_eval_size <= 0 or external_eval_size >= len(external_samples):
            eval_external = list(external_samples)
        else:
            eval_external = rng.sample(external_samples, external_eval_size)
        hk_eval_cap = 500
        eval_hk = (
            rng.sample(hk_samples, min(hk_eval_cap, len(hk_samples))) if hk_samples else []
        )

        self.train_dataset = train_data
        self.eval_datasets = {
            # "known" slot → "Train Known Accuracy": HighlyKnown subset (empty if ratio=0)
            "known": eval_hk,
            # "unknown" slot stays empty — external source gets its own dedicated metric track
            "unknown": [],
            # held-out EntityQuestions dev → "Val General Accuracy"
            "general": dev_data,
        }
        self.actual_training_data = {
            "known": eval_hk,
            "unknown": [],
            "unknown_original": [],
            "unknown_synthetic": [],
        }
        # Dedicated external-source train-subset eval — logged separately as "<Name> Train Accuracy"
        # / train_<name>_accuracy.
        self._external_train_eval_subset = eval_external
        self._external_train_eval_name = source_name
        # Sync training_size so downstream code (fallback attempts, scaling) sees the real count.
        self.training_size = len(train_data)
        logger.info(
            f"✅ {source_name} training set built: {len(train_data)} train "
            f"({len(external_samples)} {source_name} + {len(hk_samples)} HighlyKnown), "
            f"{len(dev_data)} held-out eval examples"
        )
        logger.info(
            f"📊 Per-epoch train eval: "
            f"{len(eval_hk)} HighlyKnown (→ 'Train Known Acc', capped at {hk_eval_cap}) + "
            f"{len(eval_external)} {source_name} (→ '{source_name} Train Acc', "
            f"{'all' if external_eval_size in (None, 0) or external_eval_size >= len(external_samples) else 'capped at ' + str(external_eval_size)})"
        )

    def create_training_datasets_alpaca(
        self,
        alpaca_total: int,
        highly_known_ratio: float,
        alpaca_eval_size: Optional[int] = None,
    ) -> None:
        """Build training set from tatsu-lab/alpaca with optional HighlyKnown mixin from EQ."""
        self._create_external_training_datasets(
            loader=self.load_alpaca_training_samples,
            source_name="Alpaca",
            total=alpaca_total,
            highly_known_ratio=highly_known_ratio,
            external_eval_size=alpaca_eval_size,
        )

    def create_training_datasets_triviaqa_with_eq(
        self,
        triviaqa_total: int,
        highly_known_ratio: float,
        triviaqa_eval_size: Optional[int] = None,
    ) -> None:
        """Build training set from TriviaQA with optional HighlyKnown mixin from EQ.

        Distinct from --triviaqa_only: this mode preserves EQ held-out eval for forgetting curves.
        """
        self._create_external_training_datasets(
            loader=self.load_triviaqa_training_samples,
            source_name="TriviaQA",
            total=triviaqa_total,
            highly_known_ratio=highly_known_ratio,
            external_eval_size=triviaqa_eval_size,
        )

    def create_training_datasets_alpaca_eq(
        self,
        parquet_path: str,
        category_col: Optional[str] = None,
        held_out_size: int = 500,
        train_known_size: int = -1,
        train_unknown_size: int = -1,
        train_nonfactual_size: int = -1,
        train_eq_size: int = 0,
        eval_max_examples_per_slice: Optional[int] = None,
        eval_max_alpaca_per_slice: Optional[int] = 200,
        seed: int = 42,
    ) -> None:
        """Build training/eval datasets from the SliCK-classified Alpaca-EQ parquet.

        Splits:
          - factual rows (has_factual_knowledge=True AND eq_skipped=False) → carve off
            `held_out_size` for eval only; the rest split into "known" (HighlyKnown /
            MaybeKnown / WeaklyKnown) and "unknown" (SliCK Unknown).
          - non-factual rows (has_factual_knowledge=False) → separate bucket.

        Training set = sampled known + unknown + non-factual (sizes controlled by flags),
        all in Alpaca format (Q = instruction[+input], A = output).

        Per-epoch eval runs on six slices, BOTH formats per slice:
          - held_out / {alpaca,eq}
          - train_known / {alpaca,eq}
          - train_unknown / {alpaca,eq}

        Logged to wandb as eval/<slice>/<format>_accuracy (e.g. eval/held_out/alpaca_accuracy).
        """
        logger.info(f"📚 Alpaca-EQ mode: loading classified parquet {parquet_path}")
        df = pd.read_parquet(parquet_path)
        logger.info(f"  parquet rows: {len(df)}; columns: {list(df.columns)}")

        if not category_col:
            cands = [c for c in df.columns if c.startswith('category_')]
            if not cands:
                raise ValueError(
                    "No SliCK category column found (expected a 'category_*' column). "
                    "Pass --alpaca_eq_category_col explicitly."
                )
            category_col = cands[0]
            logger.info(f"  auto-detected SliCK category column: {category_col}")

        required = {'instruction', 'output', 'has_factual_knowledge', 'eq_question', 'eq_answer', 'eq_skipped', category_col}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Parquet is missing required columns: {sorted(missing)}")

        # Also write the SliCK label under the training-model's expected category column key
        # (e.g. category_Qwen2.5-1.5B) so evaluate_on_dataset's per-class breakdown works
        # automatically without needing the eval pipeline to know about the SliCK model name.
        expected_eval_col = self._get_category_column_name()
        if expected_eval_col != category_col:
            logger.info(
                f"  also storing category under '{expected_eval_col}' (training model's expected key) "
                f"so per-class eval breakdown picks up the SliCK label"
            )

        def _alpaca_row(r):
            instr = (r.get('instruction') or '').strip()
            inp = (r.get('input') or '').strip()
            q = instr if not inp else f"{instr}\n\n{inp}"
            slick_label = r.get(category_col, 'UNK')
            return {
                "question": q,
                "answer": (r.get('output') or '').strip(),
                "relation": "Alpaca",
                category_col: slick_label,
                expected_eval_col: slick_label,
                "category": slick_label,
                "alpaca_index": r.get('alpaca_index'),
                "_source_format": "alpaca",
            }

        def _eq_row(r):
            slick_label = r.get(category_col, 'UNK')
            return {
                "question": (r.get('eq_question') or '').strip(),
                "answer": (r.get('eq_answer') or '').strip(),
                "relation": r.get('wikidata_relation', 'UNK') or 'UNK',
                category_col: slick_label,
                expected_eval_col: slick_label,
                "category": slick_label,
                "alpaca_index": r.get('alpaca_index'),
                "_source_format": "eq",
            }

        # Slice the dataframe.
        factual_mask = (df['has_factual_knowledge'] == True) & (df['eq_skipped'] == False)
        factual = df[factual_mask].copy()
        nonfactual = df[df['has_factual_knowledge'] == False].copy()
        logger.info(f"  factual (with EQ pair): {len(factual)}; non-factual: {len(nonfactual)}")

        # Hold-out carve (must not overlap with training).
        rng = np.random.RandomState(seed)
        fact_indices = list(factual.index)
        rng.shuffle(fact_indices)
        if held_out_size > len(fact_indices):
            logger.warning(f"  held_out_size={held_out_size} > available factual ({len(fact_indices)}); using all.")
            held_out_size = len(fact_indices)
        held_out_idx = fact_indices[:held_out_size]
        remaining_idx = fact_indices[held_out_size:]
        held_out_df = factual.loc[held_out_idx]
        remaining_df = factual.loc[remaining_idx]
        logger.info(f"  held-out: {len(held_out_df)}; remaining factual for train pools: {len(remaining_df)}")

        # Split remaining into known / unknown by SliCK category.
        known_mask = remaining_df[category_col].isin(['HighlyKnown', 'MaybeKnown', 'WeaklyKnown'])
        known_pool = remaining_df[known_mask]
        unknown_pool = remaining_df[remaining_df[category_col] == 'Unknown']
        logger.info(f"  known pool: {len(known_pool)}; unknown pool: {len(unknown_pool)}")

        # Sample training subsets (reproducible).
        #   n  < 0  → use the entire pool (no cap)
        #   n == 0  → exclude this bucket entirely
        #   n  > 0  → cap at min(n, len(pool))
        def _sample(pool, n):
            if len(pool) == 0 or n == 0:
                return pool.iloc[:0]
            if n < 0 or n >= len(pool):
                # No cap (or cap is larger than pool) → use everything, deterministic order.
                return pool.sample(frac=1.0, random_state=seed)
            return pool.sample(n=n, random_state=seed)

        train_known_df = _sample(known_pool, train_known_size)
        train_unknown_df = _sample(unknown_pool, train_unknown_size)
        train_nonfactual_df = _sample(nonfactual, train_nonfactual_size)

        # Optional EQ-style training mixin: sample HighlyKnown rows (excluding held-out) and
        # add them as EQ-format {eq_question, eq_answer} pairs so the model also learns the
        # short-answer format on facts it already knows well. Independent of train_known —
        # may overlap (the same fact in both Alpaca and EQ forms, which is the point).
        hk_pool = remaining_df[remaining_df[category_col] == 'HighlyKnown']
        train_eq_df = _sample(hk_pool, train_eq_size)

        # Training rows — Alpaca format for known/unknown/nonfactual; EQ format for the mixin.
        train_rows: List[Dict] = []
        for _, r in train_known_df.iterrows():
            train_rows.append(_alpaca_row(r))
        for _, r in train_unknown_df.iterrows():
            train_rows.append(_alpaca_row(r))
        for _, r in train_nonfactual_df.iterrows():
            train_rows.append(_alpaca_row(r))
        for _, r in train_eq_df.iterrows():
            train_rows.append(_eq_row(r))
        random.Random(seed).shuffle(train_rows)

        # Eval slices — both formats per slice with separate caps.
        # Alpaca-format eval is much slower (long generation) so default to a small sample.
        # EQ-format eval is short-answer, fast — leave uncapped by default.
        def _cap(rows, max_n):
            if max_n and max_n > 0 and len(rows) > max_n:
                return random.Random(seed).sample(rows, max_n)
            return rows

        held_out_alpaca = _cap([_alpaca_row(r) for _, r in held_out_df.iterrows()], eval_max_alpaca_per_slice)
        held_out_eq     = _cap([_eq_row(r) for _, r in held_out_df.iterrows()],     eval_max_examples_per_slice)
        tk_alpaca = _cap([_alpaca_row(r) for _, r in train_known_df.iterrows()], eval_max_alpaca_per_slice)
        tk_eq     = _cap([_eq_row(r) for _, r in train_known_df.iterrows()],     eval_max_examples_per_slice)
        tu_alpaca = _cap([_alpaca_row(r) for _, r in train_unknown_df.iterrows()], eval_max_alpaca_per_slice)
        tu_eq     = _cap([_eq_row(r) for _, r in train_unknown_df.iterrows()],     eval_max_examples_per_slice)

        # Generation params: Alpaca eval needs longer windows; EQ eval is short-answer.
        a_max_new = int(getattr(self, 'alpaca_eq_eval_max_new_tokens', 256))
        a_prompt = int(getattr(self, 'alpaca_eq_eval_prompt_max_length', 512))
        eq_max_new = 20
        eq_prompt = 256

        self._aux_eval_subsets = {
            "held_out/alpaca":     {"examples": held_out_alpaca, "max_new_tokens": a_max_new, "prompt_max_length": a_prompt},
            "held_out/eq":         {"examples": held_out_eq,     "max_new_tokens": eq_max_new, "prompt_max_length": eq_prompt},
            "train_known/alpaca":  {"examples": tk_alpaca,       "max_new_tokens": a_max_new, "prompt_max_length": a_prompt},
            "train_known/eq":      {"examples": tk_eq,           "max_new_tokens": eq_max_new, "prompt_max_length": eq_prompt},
            "train_unknown/alpaca":{"examples": tu_alpaca,       "max_new_tokens": a_max_new, "prompt_max_length": a_prompt},
            "train_unknown/eq":    {"examples": tu_eq,           "max_new_tokens": eq_max_new, "prompt_max_length": eq_prompt},
        }

        self.train_dataset = train_rows
        self.training_size = len(train_rows)
        # Keep the legacy slots wired up — put held-out EQ in "general" so existing dev/general
        # accuracy keys still populate; "known"/"unknown" stay empty (aux subsets cover them).
        self.eval_datasets = {"known": [], "unknown": [], "general": held_out_eq}
        self.actual_training_data = {"known": [], "unknown": [], "unknown_original": [], "unknown_synthetic": []}

        logger.info(
            f"✅ Alpaca-EQ training set built: {len(train_rows)} train "
            f"(alpaca-fmt: known={len(train_known_df)} + unknown={len(train_unknown_df)} + non-factual={len(train_nonfactual_df)}; "
            f"eq-fmt: HighlyKnown={len(train_eq_df)})"
        )
        logger.info(
            f"📊 Per-epoch aux eval slices: "
            + ", ".join(f"{n}({len(cfg['examples'])})" for n, cfg in self._aux_eval_subsets.items())
        )

        # ----- Comprehensive dataset summary -----
        from collections import Counter as _Counter
        slick_labels = ['HighlyKnown', 'MaybeKnown', 'WeaklyKnown', 'Unknown']

        def _slick_breakdown(sub_df):
            counts = _Counter(sub_df[category_col]) if len(sub_df) > 0 else _Counter()
            return {lbl: counts.get(lbl, 0) for lbl in slick_labels}

        def _rel_top(sub_df, k=5):
            if len(sub_df) == 0 or 'wikidata_relation' not in sub_df.columns:
                return []
            return _Counter(sub_df['wikidata_relation']).most_common(k)

        logger.info("=" * 72)
        logger.info("📋 Alpaca-EQ DATASET COMPOSITION SUMMARY")
        logger.info("=" * 72)
        logger.info(f"Source parquet: {parquet_path}")
        logger.info(f"SliCK category column (parquet): {category_col}; "
                    f"mirrored under '{expected_eval_col}' for eval per-class breakdown.")
        logger.info(f"Total parquet rows: {len(df)}  (factual+EQ={len(factual)}, non-factual={len(nonfactual)})")
        logger.info("")
        logger.info(f"{'subset':<22} {'size':>7}  {'HK':>6} {'MK':>6} {'WK':>6} {'Unk':>6}   top relations")
        logger.info("-" * 72)
        # We log strictly the subsets being USED downstream.
        _subsets = [
            ("held_out (eval)",       held_out_df),
            ("train_known (alpaca)",  train_known_df),
            ("train_unknown (alpaca)",train_unknown_df),
            ("train_eq (HK only)",    train_eq_df),
            ("train_nonfactual",      train_nonfactual_df),
        ]
        for name, sub in _subsets:
            bd = _slick_breakdown(sub)
            rels = _rel_top(sub, k=3)
            rels_str = ", ".join(f"{r}={c}" for r, c in rels) if rels else "-"
            logger.info(
                f"{name:<22} {len(sub):>7}  "
                f"{bd['HighlyKnown']:>6} {bd['MaybeKnown']:>6} {bd['WeaklyKnown']:>6} {bd['Unknown']:>6}   {rels_str}"
            )
        logger.info("-" * 72)
        logger.info(
            f"{'TRAIN total':<22} {len(train_rows):>7}  "
            f"(alpaca-fmt={len(train_known_df) + len(train_unknown_df) + len(train_nonfactual_df)}, "
            f"eq-fmt={len(train_eq_df)})"
        )

        # Sanity: confirm MaybeKnown actually flows into training (was a worry).
        train_known_bd = _slick_breakdown(train_known_df)
        if train_known_bd['MaybeKnown'] == 0 and (known_pool[category_col] == 'MaybeKnown').sum() > 0:
            logger.warning(
                "⚠️  No MaybeKnown rows ended up in train_known despite being in the pool. "
                "Check the sampling — this should not happen."
            )
        else:
            logger.info(
                f"✔ MaybeKnown is included in train_known: {train_known_bd['MaybeKnown']} rows "
                f"(HK={train_known_bd['HighlyKnown']}, WK={train_known_bd['WeaklyKnown']})"
            )
        logger.info("=" * 72)
