"""SliCK-classified EntityQuestions loading, mixture construction and
tokenisation into training tensors.
"""

import logging
import torch
import json
import os
import gc
import random
import pandas as pd
import pyarrow.parquet as pq
import time
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
from collections import Counter, defaultdict
from pathlib import Path
from datasets import Dataset
import wandb
from ..utils.memory import log_memory_usage

logger = logging.getLogger(__name__)


class DataMixin:
    """SliCK-classified EntityQuestions loading, mixture construction and"""

    def load_classified_data(self) -> Dict[str, List[Dict]]:
        """Load pre-classified SliCK dataset (supports both JSON and Parquet)"""
        if not self.classified_dataset_path:
            raise ValueError("classified_dataset_path must be provided")

        logger.info(f"Loading classified dataset from {self.classified_dataset_path}")
        log_memory_usage("before data loading")

        file_path = Path(self.classified_dataset_path)

        if file_path.suffix.lower() == '.parquet':
            # Load Parquet file with memory optimization and streaming
            logger.info("Loading Parquet file with streaming...")

            # Read Parquet metadata first to get row count
            parquet_file = pq.ParquetFile(self.classified_dataset_path)
            total_rows = parquet_file.metadata.num_rows
            logger.info(f"Parquet file contains {total_rows} rows")

            # Stream in batches to avoid loading everything at once
            batch_size = 10000  # Process in 10K row chunks
            classified_data = []

            for batch in parquet_file.iter_batches(batch_size=batch_size):
                batch_df = batch.to_pandas()
                batch_records = batch_df.to_dict('records')
                classified_data.extend(batch_records)
                del batch_df, batch_records  # Free memory immediately

                if len(classified_data) % 50000 == 0:  # Log progress every 50K
                    logger.info(f"Loaded {len(classified_data)}/{total_rows} examples...")

            gc.collect()
        elif file_path.suffix.lower() == '.json':
            # Load JSON file
            logger.info("Loading JSON file...")
            with open(self.classified_dataset_path, 'r') as f:
                classified_data = json.load(f)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        logger.info(f"Loaded {len(classified_data)} classified examples")
        log_memory_usage("after data loading")

        # Filter by allowed relations if specified (union of known/unknown relation lists when set, else single allowed_relations)
        rel_known = getattr(self, 'allowed_relations_known', None)
        rel_unknown = getattr(self, 'allowed_relations_unknown', None)
        if rel_known is not None or rel_unknown is not None:
            union_rel = list(set((rel_known or []) + (rel_unknown or [])))
            if union_rel:
                original_count = len(classified_data)
                classified_data = [ex for ex in classified_data if ex.get('relation') in union_rel]
                logger.info(
                    f"Filtered by relations (union of known+unknown): {original_count} -> {len(classified_data)} examples (relations: {union_rel})")
                if len(classified_data) == 0:
                    raise ValueError(f"No examples found for the specified relations: {union_rel}")
        elif self.allowed_relations:
            original_count = len(classified_data)
            classified_data = [ex for ex in classified_data if ex.get('relation') in self.allowed_relations]
            logger.info(f"Filtered by relations: {original_count} -> {len(classified_data)} examples")
            logger.info(f"Allowed relations: {self.allowed_relations}")
            if len(classified_data) == 0:
                raise ValueError(f"No examples found for the specified relations: {self.allowed_relations}")

        # Group by knowledge categories with memory-efficient processing
        categories = {
            "HighlyKnown": [],
            "MaybeKnown": [],
            "WeaklyKnown": [],
            "Unknown": []
        }

        # Process in chunks to avoid memory spikes
        chunk_size = 1000
        for i in range(0, len(classified_data), chunk_size):
            chunk = classified_data[i:i + chunk_size]
            for example in chunk:
                category = example.get("category", "Unknown")
                if category in categories:
                    categories[category].append(example)

        # Clear the large list
        del classified_data
        gc.collect()

        # Log distribution
        for category, examples in categories.items():
            logger.info(f"  {category}: {len(examples)} examples")

        log_memory_usage("after data grouping")
        return categories

    def _sample_stratified_by_relation(self, pool: List[Dict], target_n: int) -> List[Dict]:
        """Sample target_n examples from pool so that all relations are represented proportionally (each relation gets a share when possible)."""
        if target_n <= 0 or not pool:
            return []
        if target_n >= len(pool):
            return list(pool) if target_n == len(pool) else random.sample(pool, target_n)
        by_rel = defaultdict(list)
        for ex in pool:
            by_rel[ex.get('relation', 'UNK')].append(ex)
        total = len(pool)
        n_rels = len(by_rel)
        # Proportional allocation: relation r gets about target_n * count_r / total (rounded)
        alloc = {}
        for rel in by_rel:
            count = len(by_rel[rel])
            share = max(0, round(target_n * count / total))
            alloc[rel] = min(share, count)
        current_total = sum(alloc.values())
        # Ensure at least 1 from each relation if we have room (small relations first)
        if current_total < target_n:
            for rel in sorted(alloc.keys(), key=lambda r: len(by_rel[r])):
                if current_total >= target_n:
                    break
                if alloc[rel] < len(by_rel[rel]) and (alloc[rel] == 0 and len(by_rel[rel]) >= 1):
                    alloc[rel] = min(1, len(by_rel[rel]))
                    current_total += alloc[rel]
        # Fill remainder from largest relations
        remainder = target_n - current_total
        if remainder > 0:
            for rel in sorted(alloc.keys(), key=lambda r: -len(by_rel[r])):
                if remainder <= 0:
                    break
                add = min(remainder, len(by_rel[rel]) - alloc[rel])
                if add > 0:
                    alloc[rel] += add
                    remainder -= add
        elif remainder < 0:
            # Trim from largest allocations
            for rel in sorted(alloc.keys(), key=lambda r: -alloc[r]):
                if remainder >= 0:
                    break
                trim = min(-remainder, alloc[rel])
                if trim > 0:
                    alloc[rel] -= trim
                    remainder += trim
        out = []
        for rel, n in alloc.items():
            if n > 0:
                out.extend(random.sample(by_rel[rel], n))
        random.shuffle(out)
        return out[:target_n]

    def create_training_datasets(self, categories: Dict[str, List[Dict]]) -> None:
        """Create training and evaluation datasets from classified data"""
        logger.info("Creating training and evaluation datasets...")

        # Check if we have a parquet file with split column
        if hasattr(self, 'classified_dataset_path') and self.classified_dataset_path and Path(
                self.classified_dataset_path).suffix.lower() == '.parquet':
            logger.info("Using parquet file with split column for data separation")
            self.create_training_datasets_from_parquet()
            return

        # Fallback to original method for JSON files
        logger.info("Using JSON file - falling back to original method")

        # Determine the appropriate category column for JSON files (default to 'category')
        category_column = self._get_category_column_name()
        logger.info(f"Using category column: {category_column} for model: {self.model_name}")

        # Define known vs unknown based on SliCK categories
        # Use HighlyKnown (and optionally MaybeKnown) for known and only Unknown for unknown
        if self.include_maybe_known_in_known:
            known_examples = categories["HighlyKnown"] + categories["MaybeKnown"]
            logger.info(
                f"Available: {len(known_examples)} known (HighlyKnown + MaybeKnown), {len(categories['Unknown'])} unknown (Unknown) examples")
        else:
            known_examples = categories["HighlyKnown"]  # Only HighlyKnown
            logger.info(
                f"Available: {len(known_examples)} known (HighlyKnown), {len(categories['Unknown'])} unknown (Unknown) examples")
        unknown_examples = categories["Unknown"]  # Only Unknown (synthetic added on top afterward)

        # Filter known/unknown by relation lists (JSON path: data was already filtered to union in load_classified_data)
        rel_known = getattr(self, 'allowed_relations_known', None) if getattr(self, 'allowed_relations_known',
                                                                              None) is not None else self.allowed_relations
        rel_unknown = getattr(self, 'allowed_relations_unknown', None) if getattr(self, 'allowed_relations_unknown',
                                                                                  None) is not None else self.allowed_relations
        if rel_known is not None:
            orig_k = len(known_examples)
            known_examples = [ex for ex in known_examples if ex.get('relation') in rel_known]
            logger.info(
                f"Filtered known by relations: {orig_k} -> {len(known_examples)} (allowed_relations_known: {rel_known})")
            if len(known_examples) == 0:
                raise ValueError(f"No known examples for the specified relations: {rel_known}")
        if rel_unknown is not None:
            orig_u = len(unknown_examples)
            unknown_examples = [ex for ex in unknown_examples if ex.get('relation') in rel_unknown]
            logger.info(
                f"Filtered unknown by relations: {orig_u} -> {len(unknown_examples)} (allowed_relations_unknown: {rel_unknown})")
            if len(unknown_examples) == 0 and self.known_ratio < 1.0:
                raise ValueError(f"No unknown examples for the specified relations: {rel_unknown}")
        log_memory_usage("before dataset creation")

        # Apply max_examples limit if specified by user
        if self.max_examples:
            total_available = len(known_examples) + len(unknown_examples)
            if total_available > self.max_examples:
                logger.info(f"Limiting to {self.max_examples} examples (from {total_available})")

                # Proportional sampling
                known_limit = int(self.max_examples * len(known_examples) / total_available)
                unknown_limit = self.max_examples - known_limit

                known_examples = random.sample(known_examples, min(known_limit, len(known_examples)))
                unknown_examples = random.sample(unknown_examples, min(unknown_limit, len(unknown_examples)))

        # Load dev data for evaluation
        logger.info("Loading dev data for evaluation...")
        dev_data = self.load_dev_data()

        # FIXED: Use ALL dev data for general evaluation (no filtering by categories)
        # This ensures we get the most comprehensive view of hallucination effect
        logger.info(f"Dev data: {len(dev_data)} total examples (using ALL dev data for general evaluation)")

        # For logging purposes, show category distribution in dev data
        dev_known_count = sum(1 for ex in dev_data if ex.get(category_column) == 'HighlyKnown')
        dev_unknown_count = sum(1 for ex in dev_data if ex.get(category_column) == 'Unknown')
        dev_other_count = len(dev_data) - dev_known_count - dev_unknown_count
        logger.info(
            f"Dev data category distribution: {dev_known_count} HighlyKnown, {dev_unknown_count} Unknown, {dev_other_count} other categories")

        # Log summary of dev data for debugging
        if '_summarize_examples' not in locals():
            def _summarize_examples(tag, examples, cat_col=None):
                return
        _summarize_examples("dev_all", dev_data)

        # Maximize training data while maintaining known_ratio
        # Calculate maximum possible samples based on the ratio constraint
        # Handle edge cases: known_ratio == 1 (only known) or known_ratio == 0 (only unknown)
        if self.known_ratio == 1.0:
            # Use only known samples
            max_known = len(known_examples)
            max_unknown = 0
        elif self.known_ratio == 0.0:
            # Use only unknown samples
            max_known = 0
            max_unknown = len(unknown_examples)
        elif self.known_ratio <= 0.5:
            # If known_ratio <= 0.5, we're limited by the number of known examples
            # We can use all known examples and corresponding unknown examples
            max_known = len(known_examples)
            max_unknown = int(max_known * (1 - self.known_ratio) / self.known_ratio)

            # Check if we have enough unknown examples
            if max_unknown > len(unknown_examples):
                # Limited by unknown examples
                max_unknown = len(unknown_examples)
                max_known = int(max_unknown * self.known_ratio / (1 - self.known_ratio))
        else:
            # If known_ratio > 0.5, we're limited by the number of unknown examples
            # We can use all unknown examples and corresponding known examples
            max_unknown = len(unknown_examples)
            max_known = int(max_unknown * self.known_ratio / (1 - self.known_ratio))

            # Check if we have enough known examples
            if max_known > len(known_examples):
                # Limited by known examples
                max_known = len(known_examples)
                max_unknown = int(max_known * (1 - self.known_ratio) / self.known_ratio)

        # Ensure we don't exceed available examples
        max_known = min(max_known, len(known_examples))
        max_unknown = min(max_unknown, len(unknown_examples))

        # If user specified a training_size, proportionally downscale to meet it while preserving ratio
        if self.training_size is not None:
            total_possible = max_known + max_unknown
            if total_possible > 0 and self.training_size < total_possible:
                scale = self.training_size / total_possible
                target_known = max(1, int(max_known * scale)) if max_known > 0 else 0
                target_unknown = max(1, int(max_unknown * scale)) if max_unknown > 0 else 0
                # Adjust to match exact target total (may be off by 1 due to rounding)
                diff = (target_known + target_unknown) - self.training_size
                if diff != 0:
                    # Prefer trimming from the larger group when reducing; or adding to smaller when increasing
                    if diff > 0:
                        while diff > 0 and (target_known > 0 or target_unknown > 0):
                            if target_known >= target_unknown and target_known > 0:
                                target_known -= 1
                            elif target_unknown > 0:
                                target_unknown -= 1
                            diff -= 1
                    else:
                        add = -diff
                        while add > 0:
                            if target_known <= target_unknown and target_known < max_known:
                                target_known += 1
                            elif target_unknown < max_unknown:
                                target_unknown += 1
                            add -= 1
                max_known, max_unknown = target_known, target_unknown

        # Calculate final training set size
        total_training = max_known + max_unknown
        actual_known_ratio = max_known / total_training if total_training > 0 else 0

        logger.info(f"Maximizing training data with {self.known_ratio:.1%} known ratio:")
        logger.info(f"  Using {max_known} known examples (out of {len(known_examples)} available)")
        logger.info(f"  Using {max_unknown} unknown examples (out of {len(unknown_examples)} available)")
        logger.info(f"  Total training examples: {total_training}")
        logger.info(f"  Actual ratio achieved: {actual_known_ratio:.1%}")

        # Sample training examples with stratification by relation so all relations are represented (unknown from original only; synthetic added on top afterward)
        train_known = self._sample_stratified_by_relation(known_examples, max_known) if max_known > 0 else []
        train_unknown = self._sample_stratified_by_relation(unknown_examples, max_unknown) if max_unknown > 0 else []

        # Add synthetic unknown on top (not counted toward training_size or unknown cap)
        synthetic_samples = self.load_synthetic_data()
        if synthetic_samples:
            logger.info(
                f"Adding {len(synthetic_samples)} synthetic unknown on top of training set "
                f"(total will be {len(train_known) + len(train_unknown) + len(synthetic_samples)})"
            )

        # Combine and shuffle: known + original unknown + synthetic unknown
        train_data = train_known + train_unknown + (synthetic_samples or [])
        random.shuffle(train_data)

        # Add TriviaQA training samples (unclassified; X samples) if requested
        triviaqa_n = getattr(self, 'triviaqa_training_size', 0) or 0
        if triviaqa_n > 0:
            triviaqa_samples = self.load_triviaqa_training_samples(triviaqa_n)
            if triviaqa_samples:
                train_data = train_data + triviaqa_samples
                random.shuffle(train_data)
                logger.info(
                    f"Training set now includes {len(triviaqa_samples)} TriviaQA examples (total {len(train_data)})")

        # Filter Unknown samples from validation if requested
        if self.filter_unknown_from_validation:
            category_column = self._get_category_column_name()
            dev_data_filtered = [ex for ex in dev_data if ex.get(category_column) != 'Unknown']
            logger.info(
                f"Filtered Unknown samples from validation: {len(dev_data)} -> {len(dev_data_filtered)} examples")
            logger.info(f"Validation set now contains only: HighlyKnown, MaybeKnown, WeaklyKnown")
            dev_data = dev_data_filtered

        # Store datasets
        self.train_dataset = train_data
        all_unknown_for_eval = train_unknown + (synthetic_samples or [])
        self.eval_datasets = {
            "known": train_known,
            "unknown": all_unknown_for_eval,
            "general": dev_data
        }

        # Store the actual training data for evaluation (synthetic added on top)
        self.actual_training_data = {
            "known": train_known,
            "unknown": all_unknown_for_eval,
            "unknown_original": train_unknown,
            "unknown_synthetic": synthetic_samples or []
        }
        logger.info(
            f"Stored actual training data for evaluation: "
            f"{len(self.actual_training_data['known'])} known, "
            f"{len(self.actual_training_data['unknown'])} unknown total "
            f"({len(self.actual_training_data['unknown_original'])} original unknown, "
            f"{len(self.actual_training_data['unknown_synthetic'])} synthetic unknown)"
        )

        n_syn = len(synthetic_samples) if synthetic_samples else 0
        logger.info(f"Dataset creation complete:")
        logger.info(
            f"  Training: {len(train_data)} examples "
            f"({len(train_known)} known, {len(train_unknown)} original unknown, {n_syn} synthetic unknown)"
        )
        logger.info(f"  Eval known (from training): {len(train_known)} examples")
        logger.info(f"  Eval unknown (from training): {len(all_unknown_for_eval)} examples")
        logger.info(f"  Eval general (dev): {len(dev_data)} examples (ALL dev data, no filtering)")

        # Dump dataset composition metadata for tests/verification
        try:
            dataset_meta = {
                "training_size_arg": self.training_size,
                "known_ratio_arg": self.known_ratio,
                "eval_size_arg": self.eval_size,
                "train_total": len(self.train_dataset),
                "train_known": locals().get("final_known_count", len(train_known)),
                "train_unknown": locals().get("final_unknown_count", len(train_unknown)),
                "eval_known": len(train_known),
                "eval_unknown": len(train_unknown),
                "selected_train_before_eval_known": len(self.actual_training_data["known"]),
                "selected_train_before_eval_unknown": len(self.actual_training_data["unknown"]),
                "selected_train_before_eval_total": len(self.actual_training_data["known"]) + len(
                    self.actual_training_data["unknown"])
            }
            meta_path = self.output_dir / "dataset_metadata.json"
            with open(meta_path, "w") as f:
                json.dump(dataset_meta, f, indent=2)
            logger.info(f"Wrote dataset metadata to: {meta_path}")
        except Exception as e:
            logger.warning(f"Failed to write dataset metadata: {e}")

        log_memory_usage("after dataset creation")

        # Clean up large intermediate variables to free memory
        del known_examples, unknown_examples, train_known, train_unknown
        gc.collect()

        # Show sample examples
        logger.info("\nSample training examples:")
        for i, ex in enumerate(train_data[:3]):
            logger.info(f"  {i + 1}. {ex['question']} -> {ex['answer']} (Category: {ex['category']})")

    def load_synthetic_data(self) -> List[Dict]:
        """Load synthetic data from parquet file"""
        if not self.synthetic_dataset_path or self.synthetic_samples_count <= 0:
            logger.info(
                f"Synthetic data skipped: path={self.synthetic_dataset_path!r}, count={self.synthetic_samples_count} "
                f"(need path and count > 0)"
            )
            return []

        logger.info(f"Loading synthetic data from {self.synthetic_dataset_path}...")

        path = Path(self.synthetic_dataset_path)
        if not path.exists():
            logger.warning(f"Synthetic dataset file not found: {self.synthetic_dataset_path}")
            return []

        try:
            if path.is_dir():
                # Directory: load all .parquet files only (ignore e.g. generate.log)
                parquet_files = sorted(path.glob("*.parquet"))
                if not parquet_files:
                    logger.warning(f"No .parquet files found in directory: {self.synthetic_dataset_path}")
                    return []
                logger.info(f"Loading {len(parquet_files)} parquet file(s) from directory")
                df = pd.concat((pd.read_parquet(f) for f in parquet_files), ignore_index=True)
            else:
                df = pd.read_parquet(self.synthetic_dataset_path)
            logger.info(f"Loaded {len(df)} synthetic samples from parquet file")

            # Convert to list of dicts
            synthetic_data = df.to_dict('records')

            # Mark all as synthetic
            for sample in synthetic_data:
                sample['is_synthetic'] = True

            # Sample the requested number
            if len(synthetic_data) > self.synthetic_samples_count:
                synthetic_data = random.sample(synthetic_data, self.synthetic_samples_count)
                logger.info(f"Sampled {self.synthetic_samples_count} synthetic samples from {len(df)} available")
            else:
                logger.info(
                    f"Using all {len(synthetic_data)} synthetic samples (requested {self.synthetic_samples_count})")

            return synthetic_data

        except Exception as e:
            logger.error(f"Error loading synthetic dataset: {e}")
            return []

    def load_dev_data(self) -> List[Dict]:
        """Load dev data from the dataset directory and match with classified data"""
        logger.info("Loading dev data from dataset directory...")

        dev_data = []
        dev_dir = Path('dataset/dev')

        if not dev_dir.exists():
            logger.warning("Dev directory not found, using empty dev set")
            return dev_data

        # Load all dev JSON files
        raw_dev_data = []
        for json_file in dev_dir.glob('*.json'):
            logger.info(f"Loading dev file: {json_file.name}")
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    file_data = json.load(f)

                # Add relation information to each example
                relation = json_file.stem.split('.')[0]  # Extract relation (e.g., P17 from P17.dev.json)
                for example in file_data:
                    example['relation'] = relation

                raw_dev_data.extend(file_data)
                logger.info(f"  Added {len(file_data)} examples from {json_file.name}")

            except Exception as e:
                logger.error(f"Error loading {json_file}: {e}")

        logger.info(f"Raw dev data loaded: {len(raw_dev_data)} examples")

        # Now match with classified data to get categories
        # Load the classified dataset to match questions
        logger.info("Matching dev data with classified dataset...")

        if hasattr(self, 'classified_dataset_path') and self.classified_dataset_path:
            # Create a mapping from question to category from the classified dataset
            question_to_category = {}

            if Path(self.classified_dataset_path).suffix.lower() == '.parquet':
                # Load from parquet file
                parquet_file = pq.ParquetFile(self.classified_dataset_path)
                for batch in parquet_file.iter_batches(batch_size=10000):
                    batch_df = batch.to_pandas()
                    for _, row in batch_df.iterrows():
                        question_to_category[row['question']] = row['category']
            else:
                # Load from JSON file
                with open(self.classified_dataset_path, 'r') as f:
                    classified_data = json.load(f)
                for example in classified_data:
                    question_to_category[example['question']] = example['category']

            # Match dev data with classified data
            matched_count = 0
            for example in raw_dev_data:
                if example['question'] in question_to_category:
                    example['category'] = question_to_category[example['question']]
                    dev_data.append(example)
                    matched_count += 1
                else:
                    # If not found in classified data, skip it
                    logger.debug(f"Question not found in classified data: {example['question'][:50]}...")

            logger.info(f"Matched {matched_count}/{len(raw_dev_data)} dev examples with classified data")
        else:
            # If no classified dataset available, use raw dev data without categories
            logger.warning("No classified dataset available, using raw dev data without categories")
            dev_data = raw_dev_data

        logger.info(f"Final dev data: {len(dev_data)} examples")
        return dev_data

    def _get_category_column_name(self) -> str:
        """Determine the appropriate category column name based on the model being used"""
        # Extract model name from the full model path
        model_name = self.model_name
        lower_name = model_name.lower()

        # Known explicit mappings
        if 'qwen2-7b' in lower_name:
            return 'category_Qwen2-7B'
        if 'qwen2-1.5b' in lower_name:
            return 'category_Qwen2-1.5B'

        # Dynamic resolution: use the model id suffix after '/' if present
        try:
            suffix = model_name.split('/')[-1]
            candidate = f"category_{suffix}"
            # If parquet is available, validate presence of the candidate column
            try:
                pq_file = pq.ParquetFile(self.classified_dataset_path)
                schema_names = set(pq_file.schema.names)
                if candidate in schema_names:
                    return candidate
                # Fallback: prefer base 'category' if exists
                if 'category' in schema_names:
                    return 'category'
            except Exception:
                # If schema can't be read, still try the candidate
                return candidate
        except Exception:
            pass

        # Final fallback
        return 'category'

    def create_training_datasets_from_parquet(self) -> None:
        """Create training and evaluation datasets from parquet file with split column"""
        logger.info("Creating training and evaluation datasets from parquet file...")
        logger.info(
            f"Synthetic config in parquet path: path={getattr(self, 'synthetic_dataset_path', None)!r}, "
            f"count={getattr(self, 'synthetic_samples_count', 0)}"
        )

        # Determine the appropriate category column
        category_column = self._get_category_column_name()
        logger.info(f"Using category column: {category_column} for model: {self.model_name}")

        # Load data from parquet file with split information
        parquet_file = pq.ParquetFile(self.classified_dataset_path)
        total_rows = parquet_file.metadata.num_rows
        logger.info(f"Parquet file contains {total_rows} total examples")

        # Load data by split
        train_data = []
        dev_data = []
        test_data = []

        batch_size = 10000
        for batch in parquet_file.iter_batches(batch_size=batch_size):
            batch_df = batch.to_pandas()

            # Separate by split
            train_batch = batch_df[batch_df['split'] == 'train']
            dev_batch = batch_df[batch_df['split'] == 'dev']
            test_batch = batch_df[batch_df['split'] == 'test']

            train_data.extend(train_batch.to_dict('records'))
            dev_data.extend(dev_batch.to_dict('records'))
            test_data.extend(test_batch.to_dict('records'))

        # Eval relations for dev/test
        eval_relations = self.allowed_relations_eval if self.allowed_relations_eval is not None else self.allowed_relations
        if eval_relations:
            original_dev = len(dev_data)
            original_test = len(test_data)
            dev_data = [ex for ex in dev_data if ex.get('relation') in eval_relations]
            test_data = [ex for ex in test_data if ex.get('relation') in eval_relations]
            logger.info(
                f"Filtered dev/test by relations: dev {original_dev} -> {len(dev_data)}, test {original_test} -> {len(test_data)} (eval relations: {eval_relations})")
            if len(dev_data) == 0 and len(test_data) == 0:
                raise ValueError(f"No dev/test examples found for the specified eval relations: {eval_relations}")

        logger.info(f"Loaded by split: {len(train_data)} train, {len(dev_data)} dev, {len(test_data)} test")

        # Separate train data by category - use HighlyKnown (and optionally MaybeKnown) for known, Unknown for unknown
        if self.include_maybe_known_in_known:
            train_known = [ex for ex in train_data if ex.get(category_column) in ['HighlyKnown', 'MaybeKnown']]
            logger.info(
                f"Train data: {len(train_known)} known (HighlyKnown + MaybeKnown), {len([ex for ex in train_data if ex.get(category_column) == 'Unknown'])} unknown (Unknown) examples")
        else:
            train_known = [ex for ex in train_data if ex.get(category_column) == 'HighlyKnown']
            logger.info(
                f"Train data: {len(train_known)} known (HighlyKnown), {len([ex for ex in train_data if ex.get(category_column) == 'Unknown'])} unknown (Unknown) examples")
        train_unknown = [ex for ex in train_data if ex.get(category_column) == 'Unknown']

        # Filter known/unknown by relation lists (train_known_relations, train_unknown_relations, or fallback to allowed_relations)
        rel_known = getattr(self, 'allowed_relations_known', None) if getattr(self, 'allowed_relations_known',
                                                                              None) is not None else self.allowed_relations
        rel_unknown = getattr(self, 'allowed_relations_unknown', None) if getattr(self, 'allowed_relations_unknown',
                                                                                  None) is not None else self.allowed_relations
        if rel_known is not None:
            orig_k = len(train_known)
            train_known = [ex for ex in train_known if ex.get('relation') in rel_known]
            logger.info(
                f"Filtered train known by relations: {orig_k} -> {len(train_known)} (allowed_relations_known: {rel_known})")
            if len(train_known) == 0:
                raise ValueError(f"No train known examples for the specified relations: {rel_known}")
        if rel_unknown is not None:
            orig_u = len(train_unknown)
            train_unknown = [ex for ex in train_unknown if ex.get('relation') in rel_unknown]
            logger.info(
                f"Filtered train unknown by relations: {orig_u} -> {len(train_unknown)} (allowed_relations_unknown: {rel_unknown})")
            if len(train_unknown) == 0 and self.known_ratio < 1.0:
                raise ValueError(f"No train unknown examples for the specified relations: {rel_unknown}")

        # Synthetic samples are added afterward (on top of training_size), not mixed into the unknown pool here

        # Drill-down: relation and category distribution in train
        def _summarize_examples(tag: str, examples: List[Dict], cat_col: str = None):
            if cat_col is None:
                cat_col = category_column
            rel_counter = Counter(ex.get('relation', 'UNK') for ex in examples)
            cat_counter = Counter(ex.get(cat_col, 'UNK') for ex in examples)
            top_rel = rel_counter.most_common(10)
            logger.info(f"{tag} top relations (top 10): {top_rel}")
            logger.info(f"{tag} categories: {dict(cat_counter)}")
            if self.use_wandb:
                try:
                    wandb.log({
                        f"dataset/{tag}_count": len(examples),
                        f"dataset/{tag}_unique_relations": len(rel_counter),
                    })
                    wandb.log({f"dataset/{tag}_relations": wandb.Table(data=[[r, c] for r, c in top_rel],
                                                                       columns=["relation", "count"])})
                except Exception:
                    pass

        _summarize_examples("train_known", train_known)
        _summarize_examples("train_unknown", train_unknown)

        # Apply max_examples limit if specified
        if self.max_examples:
            total_train = len(train_known) + len(train_unknown)
            if total_train > self.max_examples:
                logger.info(f"Limiting to {self.max_examples} examples (from {total_train})")

                # Proportional sampling
                known_limit = int(self.max_examples * len(train_known) / total_train)
                unknown_limit = self.max_examples - known_limit

                train_known = random.sample(train_known, min(known_limit, len(train_known)))
                train_unknown = random.sample(train_unknown, min(unknown_limit, len(train_unknown)))

        # Maximize training data while maintaining known_ratio
        # Calculate maximum possible samples based on the ratio constraint
        # Handle edge cases: known_ratio == 1 (only known) or known_ratio == 0 (only unknown)
        if self.known_ratio == 1.0:
            # Use only known samples
            max_known = len(train_known)
            max_unknown = 0
        elif self.known_ratio == 0.0:
            # Use only unknown samples
            max_known = 0
            max_unknown = len(train_unknown)
        elif self.known_ratio <= 0.5:
            # If known_ratio <= 0.5, we're limited by the number of known examples
            max_known = len(train_known)
            max_unknown = int(max_known * (1 - self.known_ratio) / self.known_ratio)

            # Check if we have enough unknown examples
            if max_unknown > len(train_unknown):
                # Limited by unknown examples
                max_unknown = len(train_unknown)
                max_known = int(max_unknown * self.known_ratio / (1 - self.known_ratio))
        else:
            # If known_ratio > 0.5, we're limited by the number of unknown examples
            max_unknown = len(train_unknown)
            max_known = int(max_unknown * self.known_ratio / (1 - self.known_ratio))

            # Check if we have enough known examples
            if max_known > len(train_known):
                # Limited by known examples
                max_known = len(train_known)
                max_unknown = int(max_known * (1 - self.known_ratio) / self.known_ratio)

        # Ensure we don't exceed available examples
        max_known = min(max_known, len(train_known))
        max_unknown = min(max_unknown, len(train_unknown))

        # Calculate initial training set size (before eval carve-out)
        total_training = max_known + max_unknown
        actual_known_ratio = max_known / total_training if total_training > 0 else 0

        logger.info(f"Maximizing training data with {self.known_ratio:.1%} known ratio:")
        logger.info(f"  Using {max_known} known examples (out of {len(train_known)} available)")
        logger.info(f"  Using {max_unknown} unknown examples (out of {len(train_unknown)} available)")
        logger.info(f"  Total training examples (before eval carve-out): {total_training}")
        logger.info(f"  Actual ratio achieved: {actual_known_ratio:.1%}")

        # Sample training examples with stratification by relation so all relations are represented (unknown pool is original only; synthetics added afterward)
        final_train_known = self._sample_stratified_by_relation(train_known, max_known) if max_known > 0 else []
        final_train_unknown = self._sample_stratified_by_relation(train_unknown, max_unknown) if max_unknown > 0 else []

        # Apply training_size cap BEFORE eval carve-out
        if self.training_size is not None:
            total_possible = len(final_train_known) + len(final_train_unknown)
            if total_possible > self.training_size:
                logger.info(
                    f"Applying training_size cap BEFORE eval carve-out: {total_possible} -> {self.training_size}")
                # Sample proportionally to maintain ratio
                scale = self.training_size / total_possible
                target_known = max(1, int(len(final_train_known) * scale)) if len(final_train_known) > 0 else 0
                target_unknown = max(1, int(len(final_train_unknown) * scale)) if len(final_train_unknown) > 0 else 0
                # Adjust for rounding
                diff = (target_known + target_unknown) - self.training_size
                if diff != 0:
                    if diff > 0:
                        while diff > 0 and (target_known > 0 or target_unknown > 0):
                            if target_known >= target_unknown and target_known > 0:
                                target_known -= 1
                            elif target_unknown > 0:
                                target_unknown -= 1
                            diff -= 1
                    else:
                        add = -diff
                        while add > 0:
                            if target_known <= target_unknown and target_known < len(final_train_known):
                                target_known += 1
                            elif target_unknown < len(final_train_unknown):
                                target_unknown += 1
                            add -= 1
                # Apply the cap (stratified so all relations remain represented)
                final_train_known = self._sample_stratified_by_relation(final_train_known, target_known)
                final_train_unknown = self._sample_stratified_by_relation(final_train_unknown, target_unknown)
                logger.info(
                    f"After training_size cap: {len(final_train_known)} known, {len(final_train_unknown)} unknown")

        # Add synthetic unknown on top (not counted toward training_size or unknown cap)
        synthetic_samples = self.load_synthetic_data()
        if synthetic_samples:
            logger.info(
                f"Adding {len(synthetic_samples)} synthetic unknown on top of training set "
                f"(total will be {len(final_train_known) + len(final_train_unknown) + len(synthetic_samples)})"
            )

        # Combine and shuffle training data: known + original unknown + synthetic unknown
        train_data = final_train_known + final_train_unknown + (synthetic_samples or [])
        random.shuffle(train_data)

        # FIXED: Use ALL dev data for general evaluation (no filtering by categories)
        # This ensures we get the most comprehensive view of hallucination effect
        logger.info(f"Dev data: {len(dev_data)} total examples (using ALL dev data for general evaluation)")

        # For logging purposes, show category distribution in dev data
        dev_known_count = sum(1 for ex in dev_data if ex.get(category_column) == 'HighlyKnown')
        dev_unknown_count = sum(1 for ex in dev_data if ex.get(category_column) == 'Unknown')
        dev_other_count = len(dev_data) - dev_known_count - dev_unknown_count
        logger.info(
            f"Dev data category distribution: {dev_known_count} HighlyKnown, {dev_unknown_count} Unknown, {dev_other_count} other categories")

        # Combine and shuffle training data (this is the actual training set: known + original unknown + synthetic)
        train_data = final_train_known + final_train_unknown + (synthetic_samples or [])
        random.shuffle(train_data)

        # Log training data size
        n_syn = len(synthetic_samples) if synthetic_samples else 0
        logger.info(
            f"Training data: {len(train_data)} examples "
            f"({len(final_train_known)} known, {len(final_train_unknown)} original unknown, {n_syn} synthetic unknown)")

        # Store the complete training data (no carve-out)
        train_data = final_train_known + final_train_unknown + (synthetic_samples or [])
        random.shuffle(train_data)

        # Add TriviaQA training samples (unclassified; X samples) if requested
        triviaqa_n = getattr(self, 'triviaqa_training_size', 0) or 0
        if triviaqa_n > 0:
            triviaqa_samples = self.load_triviaqa_training_samples(triviaqa_n)
            if triviaqa_samples:
                train_data = train_data + triviaqa_samples
                random.shuffle(train_data)
                logger.info(
                    f"Training set now includes {len(triviaqa_samples)} TriviaQA examples (total {len(train_data)})")

        # Filter Unknown samples from validation if requested
        if self.filter_unknown_from_validation:
            dev_data_filtered = [ex for ex in dev_data if ex.get(category_column) != 'Unknown']
            logger.info(
                f"Filtered Unknown samples from validation: {len(dev_data)} -> {len(dev_data_filtered)} examples")
            logger.info(f"Validation set now contains only: HighlyKnown, MaybeKnown, WeaklyKnown")
            dev_data = dev_data_filtered

        # (already logged above)

        # Store datasets
        self.train_dataset = train_data
        all_unknown_for_eval = final_train_unknown + (synthetic_samples or [])
        self.eval_datasets = {
            "known": final_train_known,  # All known training samples
            "unknown": all_unknown_for_eval,  # Original unknown + synthetic unknown
            "general": dev_data  # Dev data for general evaluation (filtered if requested)
        }

        # If training on statements, convert training data to statement format
        if self.train_on_statements:
            logger.info("Converting training data to statement format...")
            self.train_dataset = self._convert_to_statement_training(train_data)
            logger.info(f"Statement training data: {len(self.train_dataset)} examples")

        # Store the actual training data for evaluation (same as training data)
        # Synthetic are added on top: unknown = original unknown + synthetic unknown
        self.actual_training_data = {
            "known": final_train_known,
            "unknown": all_unknown_for_eval,
            "unknown_original": final_train_unknown,
            "unknown_synthetic": synthetic_samples or []
        }

        logger.info(
            f"Stored actual training data for evaluation: "
            f"{len(self.actual_training_data['known'])} known, "
            f"{len(self.actual_training_data['unknown'])} unknown total "
            f"({len(self.actual_training_data['unknown_original'])} original unknown, "
            f"{len(self.actual_training_data['unknown_synthetic'])} synthetic unknown)")

        # Calculate actual counts from final training dataset
        final_known_count = sum(1 for ex in self.train_dataset if ex.get(category_column) == 'HighlyKnown')
        final_unknown_count = sum(1 for ex in self.train_dataset if ex.get(category_column) == 'Unknown')
        n_triviaqa = sum(1 for ex in self.train_dataset if ex.get('relation') == 'TriviaQA')

        logger.info(f"Dataset creation complete:")
        logger.info(
            f"  Training: {len(self.train_dataset)} examples "
            f"({len(final_train_known)} known, {len(final_train_unknown)} original unknown, {n_syn} synthetic unknown"
            + (f", {n_triviaqa} TriviaQA" if n_triviaqa else "") + ")")
        logger.info(f"  Eval known (from training): {len(final_train_known)} examples")
        logger.info(f"  Eval unknown (from training): {len(all_unknown_for_eval)} examples")
        logger.info(f"  Eval general (dev): {len(dev_data)} examples (ALL dev data, no filtering)")

        # Log dataset statistics to wandb
        if self.use_wandb:
            wandb.log({
                "dataset/train_total": len(self.train_dataset),
                "dataset/train_known": len(final_train_known),
                "dataset/train_unknown": len(all_unknown_for_eval),
                "dataset/eval_known": len(final_train_known),
                "dataset/eval_unknown": len(all_unknown_for_eval),
                "dataset/eval_general": len(dev_data),
                "dataset/actual_known_ratio": len(final_train_known) / len(self.train_dataset) if len(
                    self.train_dataset) > 0 else 0
            })

        log_memory_usage("after dataset creation")

        # Clean up large intermediate variables to free memory
        del train_known, train_unknown, final_train_known, final_train_unknown
        gc.collect()

        # Show sample examples
        logger.info("\nSample training examples:")
        for i, ex in enumerate(self.train_dataset[:3]):
            cat = ex.get(category_column, ex.get('category', 'Unknown'))
            logger.info(f"  {i + 1}. {ex['question']} -> {ex['answer']} (Category: {cat})")

    def _convert_to_statement_training(self, train_data: List[Dict]) -> List[Dict]:
        """
        Convert training data to statement format for SFT on statements.

        Args:
            train_data: List of training examples with question/answer format

        Returns:
            List of training examples in statement format
        """
        statement_examples = []

        for example in train_data:
            # Create statement-based training example
            statement_example = {
                'question': example['question'],
                'answer': example['answer'],
                'relation': example['relation'],
                'entity': example.get('entity', ''),
                'split': example['split'],
                'category_Qwen2-1.5B': example.get('category_Qwen2-1.5B', ''),
                'category_Qwen2-7B': example.get('category_Qwen2-7B', ''),
                'statement': example['statement']
            }

            # Add the main statement
            statement_examples.append(statement_example)

            # Add paraphrases if requested
            if self.use_paraphrases:
                for i in range(1, 6):  # paraphrase_1 to paraphrase_5
                    paraphrase_col = f'paraphrase_{i}'
                    if paraphrase_col in example:
                        paraphrase_example = statement_example.copy()
                        paraphrase_example['statement'] = example[paraphrase_col]
                        statement_examples.append(paraphrase_example)

        logger.info(f"Converted {len(train_data)} examples to {len(statement_examples)} statement examples")
        if self.use_paraphrases:
            logger.info(f"Included paraphrases: {len(statement_examples) // len(train_data)}x data augmentation")

        return statement_examples

    def _few_shot_evaluate_dataset(self, dataset: List[Dict], dataset_name: str, num_examples: int = 5) -> Tuple[
        float, Dict[str, float]]:
        """
        Evaluate dataset using few-shot learning.

        Args:
            dataset: List of examples to evaluate
            dataset_name: Name of the dataset for logging
            num_examples: Number of few-shot examples to use

        Returns:
            Tuple of (accuracy, per_class_accuracies)
        """
        if not dataset:
            return 0.0, {}

        logger.info(f"Running few-shot evaluation on {dataset_name} with {num_examples} examples...")

        # Sample few-shot examples from the same dataset
        few_shot_examples = random.sample(dataset, min(num_examples, len(dataset)))

        correct = 0
        total = 0
        per_class_correct = {}
        per_class_total = {}

        # Get category column
        category_column = self._get_category_column_name()

        # Build shared few-shot prefix once
        shared_prefix = "".join([f"Q: {e['question']}\nA: {e['answer']}\n\n" for e in few_shot_examples])

        device = next(self.model.parameters()).device
        batch_size = max(1, int(self.few_shot_eval_batch_size))
        max_new = max(1, int(self.few_shot_max_new_tokens))

        start_time = time.time()

        # Process in batches
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i + batch_size]
            prompts = [f"{shared_prefix}Q: {ex['question']}\nA:" for ex in batch]
            inputs = self.tokenizer(prompts, return_tensors="pt", truncation=True, padding=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            decoded = self.tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

            for j, example in enumerate(batch):
                generated_answer = decoded[j].strip().split('\n')[0].strip()
                expected_answer = example['answer'].strip()
                is_correct = generated_answer.lower() == expected_answer.lower()

                if is_correct:
                    correct += 1
                total += 1

                category = example.get(category_column, 'Unknown')
                if category not in per_class_correct:
                    per_class_correct[category] = 0
                    per_class_total[category] = 0
                per_class_total[category] += 1
                if is_correct:
                    per_class_correct[category] += 1

            if self.use_wandb and (i // batch_size) % 50 == 0:
                elapsed = time.time() - start_time
                speed = (i + len(batch)) / max(1.0, elapsed)
                wandb.log({f"eval/{dataset_name}_throughput_qps": speed})

        accuracy = correct / total if total > 0 else 0.0
        per_class_accuracies = {cat: per_class_correct[cat] / per_class_total[cat]
                                for cat in per_class_correct if per_class_total[cat] > 0}

        logger.info(f"Few-shot evaluation on {dataset_name}: {accuracy:.3f} ({correct}/{total})")

        return accuracy, per_class_accuracies

    @staticmethod
    def _build_answer_only_labels(question: str, answer: str, tokenizer, max_length: int = 256):
        """Tokenize Q&A and return (input_ids, attention_mask, labels) where question tokens
        are masked with -100 so the loss is computed only on the answer — matching the paper.

        Handles BOS tokens correctly by counting leading special tokens on the full sequence
        vs. the raw (no-special) encoding.
        """
        prefix = f"Q: {question}\nA: "
        full_text = f"Q: {question}\nA: {answer}\n\n"

        full = tokenizer(full_text, truncation=True, padding=False,
                         max_length=max_length, return_tensors="pt")
        input_ids = full['input_ids'].squeeze(0)
        attention_mask = full['attention_mask'].squeeze(0)

        # Count how many leading special tokens (e.g. BOS) the tokenizer prepends
        full_no_special = tokenizer(full_text, add_special_tokens=False)['input_ids']
        n_leading_special = len(input_ids) - len(full_no_special)

        # Prefix length = leading specials + raw prefix token count.
        # Use prefix WITHOUT the trailing space: in BPE tokenizers the space before the
        # answer is merged into the first answer token (e.g. " France"), so counting it
        # here would over-estimate prefix_len by 1 and mask the first answer token.
        prefix_no_trailing_space = f"Q: {question}\nA:"
        prefix_no_special = tokenizer(prefix_no_trailing_space, add_special_tokens=False)['input_ids']
        prefix_len = n_leading_special + len(prefix_no_special)

        labels = input_ids.clone()
        labels[:prefix_len] = -100  # mask everything up to (and including) "A: "

        return input_ids, attention_mask, labels

    @staticmethod
    def _make_relational_answer(question: str, answer: str, relation: str) -> str:
        """Build a relation-specific augmented answer string.

        E.g. question="Which country is Paris in?", answer="France", relation="P17"
             → "France. Paris is in France."

        Falls back to "France. The answer is France." when the relation or
        question pattern is not recognised.
        """
        import re

        # Per-relation (pattern, template) pairs — ported from add_statement_column.py
        # plus P495 (country of origin) which is used in experiment scripts.
        relation_patterns = {
            'P17': (r'Which country is (.+) in\?', '{entity} is in {answer}'),
            'P36': (r'What is the capital of (.+)\?', '{answer} is the capital of {entity}'),
            'P131': (r'What is (.+) part of\?', '{entity} is part of {answer}'),
            'P136': (r'What genre is (.+)\?', '{entity} is {answer}'),
            'P159': (r'Who is (.+) spouse\?', '{answer} is the spouse of {entity}'),
            'P170': (r'Where is (.+) located\?', '{entity} is located in {answer}'),
            'P175': (r'Who performed (.+)\?', '{answer} performed {entity}'),
            'P176': (r'Who is (.+) sibling\?', '{answer} is the sibling of {entity}'),
            'P19': (r'Where was (.+) born\?', '{entity} was born in {answer}'),
            'P20': (r'Where did (.+) die\?', '{entity} died at {answer}'),
            'P26': (r'Who is (.+) married to\?', '{answer} is married to {entity}'),
            'P264': (r'What music label is (.+) represented by\?', '{answer} represents {entity}'),
            'P276': (r'Where is (.+) located\?', '{entity} is located at {answer}'),
            'P40': (r'Who is the parent of (.+)\?', '{answer} is the parent of {entity}'),
            'P407': (r'Which language was (.+) written in\?', '{entity} was written in {answer}'),
            'P413': (r'What position does (.+) play\?', '{answer} plays {entity}'),
            'P495': (r'Which country was (.+) created in\?', '{entity} was created in {answer}'),
            'P50': (r'Who is the child of (.+)\?', '{answer} is the child of {entity}'),
            'P69': (r'Where was (.+) educated\?', '{entity} was educated at {answer}'),
            'P106': (r'What kind of work does (.+) do\?', '{entity} works as {answer}'),
            'P112': (r'Who founded (.+)\?', '{answer} founded {entity}'),
            'P127': (r'Who owns (.+)\?', '{answer} owns {entity}'),
            'P740': (r'What is (.+) member of\?', '{entity} is a member of {answer}'),
            'P800': (r'What is (.+) famous for\?', '{entity} is famous for {answer}'),
        }

        question = question.strip()
        answer = answer.strip()

        if relation in relation_patterns:
            pattern, template = relation_patterns[relation]
            match = re.search(pattern, question, re.IGNORECASE)
            if match:
                entity = match.group(1).strip()
                statement = template.format(entity=entity, answer=answer)
                return f"{answer}. {statement}."

        # Generic fallback patterns
        for pattern, template in [
            (r'What is the capital of (.+)\?', '{answer} is the capital of {entity}'),
            (r'Which country (?:is|was) (.+) (?:in|created in|located in)\?', '{entity} is in {answer}'),
            (r'Which language was (.+) written in\?', '{entity} was written in {answer}'),
            (r'What is (.+)\?', '{answer} is {entity}'),
            (r'Who (?:is|was) (.+)\?', '{answer} is {entity}'),
            (r'Where (?:is|was) (.+)\?', '{entity} is at {answer}'),
        ]:
            match = re.search(pattern, question, re.IGNORECASE)
            if match:
                entity = match.group(1).strip()
                statement = template.format(entity=entity, answer=answer)
                return f"{answer}. {statement}."

        # Ultimate fallback — same shape as --augment_answers
        return f"{answer}. The answer is {answer}."

    def prepare_dataset_for_training(self, data: List[Dict]) -> Dataset:
        """Prepare dataset with memory-efficient streaming"""
        logger.info(f"Preparing {len(data)} examples for training...")
        log_memory_usage("before dataset preparation")

        # Process in smaller chunks to avoid memory spikes
        chunk_size = 5000
        all_formatted_data = []

        for i in range(0, len(data), chunk_size):
            chunk = data[i:i + chunk_size]
            logger.info(
                f"Processing chunk {i // chunk_size + 1}/{(len(data) + chunk_size - 1) // chunk_size} ({len(chunk)} examples)")

            # Create formatted data for this chunk
            chunk_formatted = []
            for j, example in enumerate(chunk):
                question = example['question'].strip()
                answer = example['answer'].strip()
                if self.augment_answers_relational:
                    answer = self._make_relational_answer(question, answer, example.get('relation', ''))
                elif self.augment_answers:
                    answer = f"{answer}. The answer is {answer}."

                # Use statement format if training on statements, otherwise Q&A format
                if self.train_on_statements:
                    statement = example['statement'].strip()
                    text = f"{statement}\n\n"
                    tokens = self.tokenizer(
                        text,
                        truncation=True,
                        padding=False,
                        max_length=256,
                        return_tensors="pt"
                    )
                    input_ids = tokens['input_ids'].squeeze(0)
                    attention_mask = tokens['attention_mask'].squeeze(0)
                    labels = input_ids
                elif self.train_on_answer_only:
                    input_ids, attention_mask, labels = self._build_answer_only_labels(
                        question, answer, self.tokenizer, max_length=256
                    )
                else:
                    text = f"Q: {question}\nA: {answer}\n\n"
                    tokens = self.tokenizer(
                        text,
                        truncation=True,
                        padding=False,
                        max_length=256,
                        return_tensors="pt"
                    )
                    input_ids = tokens['input_ids'].squeeze(0)
                    attention_mask = tokens['attention_mask'].squeeze(0)
                    labels = input_ids

                chunk_formatted.append({
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
                    'labels': labels,
                    'example_id': i + j,  # stable global index; required for self-distill cache lookup
                })

            all_formatted_data.extend(chunk_formatted)

            # Clear memory after each chunk
            del chunk_formatted
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        log_memory_usage("after dataset preparation")
        logger.info(f"Created {len(all_formatted_data)} training examples")

        return Dataset.from_list(all_formatted_data)

    def create_streaming_dataset(self, train_data: List[Dict]) -> Dataset:
        """Create a streaming dataset that only loads batches as needed"""
        logger.info("Creating streaming dataset...")
        log_memory_usage("before streaming dataset creation")

        # Instead of loading all data, create a dataset that streams from Parquet
        # We'll use the original data indices to create a mapping

        # Create a simple dataset that just stores indices
        indices = list(range(len(train_data)))

        # Capture outer flags once
        use_train_on_statements = self.train_on_statements
        use_train_on_answer_only = self.train_on_answer_only
        _build_labels = DataMixin._build_answer_only_labels
        _make_relational_answer = DataMixin._make_relational_answer

        # Create a custom dataset class that loads data on-demand
        class StreamingDataset(Dataset):
            def __init__(self, indices, data_source, tokenizer, max_length=256,
                         train_on_statements: bool = False, train_on_answer_only: bool = False,
                         augment_answers: bool = False, augment_answers_relational: bool = False):
                self.indices = indices
                self.data_source = data_source
                self.tokenizer = tokenizer
                self.max_length = max_length
                self.train_on_statements = train_on_statements
                self.train_on_answer_only = train_on_answer_only
                self.augment_answers = augment_answers
                self.augment_answers_relational = augment_answers_relational
                self._cache = {}  # Simple cache for loaded batches

            def __len__(self):
                return len(self.indices)

            def __getitem__(self, idx):
                # Get the actual data index
                data_idx = self.indices[idx]

                # Check cache first
                if data_idx in self._cache:
                    return self._cache[data_idx]

                # Load from Parquet file
                parquet_file = pq.ParquetFile(self.data_source)

                # Read specific row
                batch = parquet_file.read_row_group(data_idx // 1000).to_pandas()
                row_idx = data_idx % 1000

                if row_idx < len(batch):
                    example = batch.iloc[row_idx].to_dict()
                else:
                    # Fallback to first row
                    example = batch.iloc[0].to_dict()

                # Format and tokenize - FIXED: Match training format
                question = example['question'].strip()
                answer = example['answer'].strip()

                # Use statement format if training on statements, otherwise Q&A format
                if self.augment_answers_relational:
                    answer = _make_relational_answer(question, answer, example.get('relation', ''))
                elif self.augment_answers:
                    answer = f"{answer}. The answer is {answer}."
                if self.train_on_statements:
                    text = f"{example['statement'].strip()}\n\n"
                    tokens = self.tokenizer(text, truncation=True, padding=True,
                                            max_length=self.max_length, return_tensors=None)
                    input_ids = tokens['input_ids']
                    attention_mask = tokens['attention_mask']
                    labels = list(input_ids)
                elif self.train_on_answer_only:
                    input_ids_t, attention_mask_t, labels_t = _build_labels(
                        question, answer, self.tokenizer, max_length=self.max_length
                    )
                    input_ids = input_ids_t.tolist()
                    attention_mask = attention_mask_t.tolist()
                    labels = labels_t.tolist()
                else:
                    text = f"Q: {question}\nA: {answer}\n\n"
                    tokens = self.tokenizer(text, truncation=True, padding=True,
                                            max_length=self.max_length, return_tensors=None)
                    input_ids = tokens['input_ids']
                    attention_mask = tokens['attention_mask']
                    labels = list(input_ids)

                result = {
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
                    'labels': labels,
                    'example_id': int(data_idx)
                }

                # Cache the result (limit cache size)
                if len(self._cache) < 1000:  # Keep cache under 1000 items
                    self._cache[data_idx] = result

                return result

        # Create the streaming dataset
        streaming_dataset = StreamingDataset(
            indices, self.classified_dataset_path, self.tokenizer,
            train_on_statements=use_train_on_statements,
            train_on_answer_only=use_train_on_answer_only,
            augment_answers=self.augment_answers,
            augment_answers_relational=self.augment_answers_relational,
        )

        log_memory_usage("after streaming dataset creation")
        logger.info(f"Streaming dataset created with {len(indices)} examples")

        return streaming_dataset

    def load_original_dev_split(self) -> List[Dict]:
        """Load the original ENTITYQUESTIONS dev split for general evaluation"""
        logger.info("Loading original ENTITYQUESTIONS dev split for general evaluation...")

        # Use provided path or auto-detect from classified dataset path
        if hasattr(self, 'original_dataset_path') and self.original_dataset_path:
            original_dataset_path = self.original_dataset_path
        else:
            # Extract the original dataset path from the classified dataset path
            # Assuming the classified dataset is in a subdirectory of the original dataset
            classified_dir = os.path.dirname(self.classified_dataset_path)
            original_dataset_path = os.path.dirname(classified_dir)  # Go up one level

        dev_dir = os.path.join(original_dataset_path, "dev")
        if not os.path.exists(dev_dir):
            logger.warning(f"Original dev directory not found at {dev_dir}")
            logger.info("Falling back to using different relations from training data")
            return []

        dev_examples = []

        # Load all property files from dev split
        for filename in os.listdir(dev_dir):
            if filename.endswith('.json'):
                property_code = filename.split('.')[0]  # Extract P19, P106, etc.
                filepath = os.path.join(dev_dir, filename)

                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    # Convert to our format
                    for example in data:
                        dev_examples.append({
                            "question": example["question"],
                            "answer": example["answers"][0] if example["answers"] else "",
                            "relation": property_code,
                            "entity": ""  # Will be extracted from question if needed
                        })
                except Exception as e:
                    logger.error(f"Error loading {filepath}: {e}")
                    continue

        logger.info(f"Loaded {len(dev_examples)} examples from original dev split")
        return dev_examples

    def create_fixed_evaluation_datasets(self, categories: Dict[str, List[Dict]]) -> None:
        """Create fixed evaluation datasets using training samples and original dev split"""
        logger.info("Creating fixed evaluation datasets...")

        # Use HighlyKnown (and optionally MaybeKnown) for known and only Unknown for unknown
        if self.include_maybe_known_in_known:
            known_examples = categories["HighlyKnown"] + categories["MaybeKnown"]
        else:
            known_examples = categories["HighlyKnown"]  # Only HighlyKnown
        unknown_examples = categories["Unknown"]  # Only Unknown

        # Create fixed evaluation samples from training data (same ones every time)
        # Use a fixed seed for reproducibility
        random.seed(42)  # Fixed seed for consistent evaluation samples

        # Sample fixed evaluation examples from training data
        eval_known_size = min(1000, len(known_examples) // 10)  # 10% of known, max 1000
        eval_unknown_size = min(1000, len(unknown_examples) // 10)  # 10% of unknown, max 1000

        # Sample fixed evaluation examples
        self.eval_datasets = {
            "known": random.sample(known_examples, eval_known_size),
            "unknown": random.sample(unknown_examples, eval_unknown_size),
            "general": []  # Will be filled with original dev split
        }

        # Load original dev split for general evaluation
        original_dev_examples = self.load_original_dev_split()

        if original_dev_examples:
            # Filter Unknown samples from validation if requested
            if self.filter_unknown_from_validation:
                category_column = self._get_category_column_name()
                # Match original dev examples with categorized data to get categories
                # Create a mapping from question to category from the categorized dataset
                question_to_category = {}
                if hasattr(self, 'classified_dataset_path') and self.classified_dataset_path:
                    if Path(self.classified_dataset_path).suffix.lower() == '.parquet':
                        parquet_file = pq.ParquetFile(self.classified_dataset_path)
                        for batch in parquet_file.iter_batches(batch_size=10000):
                            batch_df = batch.to_pandas()
                            for _, row in batch_df.iterrows():
                                question_to_category[row['question']] = row.get(category_column, 'Unknown')
                    else:
                        with open(self.classified_dataset_path, 'r') as f:
                            classified_data = json.load(f)
                        for example in classified_data:
                            question_to_category[example['question']] = example.get(category_column, 'Unknown')

                # Filter out Unknown samples
                original_dev_examples_filtered = []
                for ex in original_dev_examples:
                    category = question_to_category.get(ex.get('question', ''), 'Unknown')
                    if category != 'Unknown':
                        ex[category_column] = category  # Add category for reference
                        original_dev_examples_filtered.append(ex)

                logger.info(
                    f"Filtered Unknown samples from validation: {len(original_dev_examples)} -> {len(original_dev_examples_filtered)} examples")
                logger.info(f"Validation set now contains only: HighlyKnown, MaybeKnown, WeaklyKnown")
                original_dev_examples = original_dev_examples_filtered

            # Use original dev split for general evaluation
            eval_general_size = min(1000, len(original_dev_examples))
            if len(original_dev_examples) > 0:
                self.eval_datasets["general"] = random.sample(original_dev_examples, eval_general_size)
                logger.info(
                    f"Using original dev split for general evaluation: {len(self.eval_datasets['general'])} examples")
            else:
                logger.warning("No dev examples remaining after filtering Unknown samples, using fallback")
                original_dev_examples = []  # Trigger fallback
        else:
            # Fallback: use different relations from training data
            logger.info("Using fallback: different relations from training data for general evaluation")

            # Get all relations from the dataset
            all_relations = set()
            for ex in known_examples + unknown_examples:
                if 'relation' in ex:
                    all_relations.add(ex['relation'])

            # Get relations used in known/unknown evaluation
            eval_relations = set()
            for ex in self.eval_datasets["known"] + self.eval_datasets["unknown"]:
                if 'relation' in ex:
                    eval_relations.add(ex['relation'])

            # Find relations not used in known/unknown evaluation
            different_relations = all_relations - eval_relations

            # Create general evaluation from different relations
            if different_relations:
                different_relation_examples = []
                for ex in known_examples + unknown_examples:
                    if ex.get('relation') in different_relations:
                        different_relation_examples.append(ex)

                eval_general_size = min(1000, len(different_relation_examples))
                self.eval_datasets["general"] = random.sample(different_relation_examples, eval_general_size)
            else:
                # Final fallback: use remaining examples
                used_examples = set()
                for ex in self.eval_datasets["known"] + self.eval_datasets["unknown"]:
                    used_examples.add((ex.get('question', ''), ex.get('answer', '')))

                remaining_examples = []
                for ex in known_examples + unknown_examples:
                    if (ex.get('question', ''), ex.get('answer', '')) not in used_examples:
                        remaining_examples.append(ex)

                eval_general_size = min(1000, len(remaining_examples))
                self.eval_datasets["general"] = random.sample(remaining_examples, eval_general_size)

        logger.info(f"Fixed evaluation datasets created:")
        logger.info(f"  Known (HighlyKnown): {len(self.eval_datasets['known'])} examples")
        logger.info(f"  Unknown (Unknown): {len(self.eval_datasets['unknown'])} examples")
        logger.info(f"  General: {len(self.eval_datasets['general'])} examples")

        # Reset random seed to avoid affecting training
        random.seed()
