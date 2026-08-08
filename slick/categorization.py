"""
SliCK (Sliding Knowledge Categories) Dataset Categorization

This script implements the exact methodology from the paper:
"Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?"

Key components:
1. Proper few-shot prompting for question answering
2. P_Correct approximation using greedy + temperature sampling
3. ENTITYQUESTIONS dataset integration
4. Knowledge categorization: HighlyKnown, MaybeKnown, WeaklyKnown, Unknown
5. Support for multiple models with memory cleanup
6. Parquet format output with model-specific column names
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from datasets import load_dataset  # optional, not required in current flow
except Exception:  # pragma: no cover
    load_dataset = None
import numpy as np
import json
import os
import argparse
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
import random
from collections import defaultdict
import logging
import pandas as pd
import gc
import time
import uuid
try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None
try:
    import wandb
except Exception:  # pragma: no cover
    wandb = None

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SliCKCategorizer:
    """
    Implements SliCK methodology for categorizing examples based on model knowledge.
    """

    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B", dataset_path: str = None, output_dir: str = ".", use_wandb: bool = False, wandb_project: str = "slick-categorization", wandb_run_name: str = None, no_cache: bool = False, num_samples: int = 5, num_exemplars_per_prompt: int = 3, cache_run_id: Optional[str] = None, self_exemplars: Optional[Dict[str, List[Dict]]] = None):
        self.model_name = model_name
        self.dataset_path = dataset_path or "./data/entityquestions"
        self.output_dir = output_dir
        self.use_wandb = use_wandb
        self.wandb_project = wandb_project
        self.wandb_run_name = wandb_run_name
        self.no_cache = no_cache
        self.num_samples = num_samples
        self.num_exemplars_per_prompt = num_exemplars_per_prompt
        # Optional self-pool exemplars (e.g. for parquet-input mode where most rows have
        # 'OTHER' or non-EQ relations). Takes precedence over EQ-loaded exemplars per key.
        self.self_exemplars = self_exemplars or {}
        self.device = self._get_device()

        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)

        # Cache file in output directory - include run ID to ensure each run gets its own cache
        # This allows resuming within a run but prevents reusing old caches between runs
        model_safe_name = model_name.replace('/', '_').replace('\\', '_')
        run_id = cache_run_id or f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
        self.cache_file = os.path.join(self.output_dir, f"slick_cache_{model_safe_name}_samples{self.num_samples}_exemplars{self.num_exemplars_per_prompt}_run{run_id}.json")
        self.cache_run_id = run_id  # Store for potential reuse within multi-model processing

        # Initialize wandb if requested
        if self.use_wandb and wandb is not None:
            self._init_wandb()

        # Load model and tokenizer
        self._load_model()

        # Load few-shot exemplars from ENTITYQUESTIONS dataset
        # This allows sampling different exemplars for each sample to increase confidence
        self.exemplars = self._load_exemplars_from_dataset()

    def _init_wandb(self):
        """Initialize wandb logging"""
        if wandb is None:
            logger.warning("Wandb not available, skipping wandb initialization")
            return

        try:
            wandb.init(
                project=self.wandb_project,
                name=self.wandb_run_name or f"slick-{self.model_name.replace('/', '-')}",
                config={
                    "model_name": self.model_name,
                    "dataset_path": self.dataset_path,
                    "output_dir": self.output_dir,
                    "device": self.device,
                    "batch_size": getattr(self, 'batch_size', 32),
                    "fast_mode": getattr(self, 'fast_mode', False),
                    "num_samples": self.num_samples,
                    "num_exemplars_per_prompt": self.num_exemplars_per_prompt
                }
            )
            logger.info(f"✅ Wandb initialized: project={self.wandb_project}, run={wandb.run.name}")
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
            self.use_wandb = False

    def cleanup_memory(self):
        """Clean up memory after processing a model"""
        logger.info("🧹 Cleaning up memory...")

        # Delete model and tokenizer
        if hasattr(self, 'model'):
            del self.model
        if hasattr(self, 'tokenizer'):
            del self.tokenizer

        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Force garbage collection
        gc.collect()

        # Log memory usage
        if psutil is not None and hasattr(psutil, 'Process'):
            process = psutil.Process()
            memory_info = process.memory_info()
            logger.info(f"Memory usage after cleanup: {memory_info.rss / 1024 / 1024:.1f} MB")

            # Log to wandb
            if self.use_wandb and wandb is not None:
                wandb.log({"memory/cleanup_mb": memory_info.rss / 1024 / 1024})

    def _get_device(self) -> str:
        """Determine the best available device."""
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def _load_model(self):
        """Load the model with maximum optimization for speed and memory efficiency."""
        logger.info(f"Loading model {self.model_name} on {self.device} (optimized for inference)")

        # Model loading optimizations
        model_kwargs = {
            "torch_dtype": torch.bfloat16 if self.device == "cuda" else torch.float32,
            "low_cpu_mem_usage": True,
            "device_map": {"": 0} if self.device == "cuda" else None,
            "attn_implementation": "flash_attention_2" if self.device == "cuda" else "eager",
        }

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="left"  # For better batching
        )

        # Set pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model with optimizations
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            **model_kwargs
        )

        # Move to device if not already there
        if self.device == "cuda" and self.model.device.type != "cuda":
            self.model = self.model.cuda()
        elif self.device == "mps" and self.model.device.type != "mps":
            self.model = self.model.to('mps')

        # Set to evaluation mode
        self.model.eval()

        # Enable optimizations
        if self.device == "cuda":
            logger.info("Using CUDA with bfloat16 and Flash Attention 2")
            # Enable memory efficient attention
            self.model.config.use_cache = True
        else:
            logger.info(f"Using {self.device} with standard optimizations")

        logger.info(f"✅ Model {self.model_name} loaded successfully on {self.device}")

        # Log memory usage
        if psutil is not None and hasattr(psutil, 'Process'):
            process = psutil.Process()
            memory_info = process.memory_info()
            logger.info(f"Memory usage after model load: {memory_info.rss / 1024 / 1024:.1f} MB")

            # Log to wandb
            if self.use_wandb and wandb is not None:
                wandb.log({"memory/model_load_mb": memory_info.rss / 1024 / 1024})

    def _load_exemplars_from_dataset(self) -> Dict[str, List[Dict]]:
        """
        Load few-shot exemplars from the ENTITYQUESTIONS dataset.
        This allows us to sample different exemplars for each relation to increase confidence.
        """
        exemplars = {}

        # Try to load from dataset
        try:
            dataset = self.load_entityquestions_dataset()

            # Group examples by relation
            for split in ["train", "dev", "test"]:
                if split in dataset:
                    for example in dataset[split]:
                        relation = example.get("relation", "default")
                        if relation not in exemplars:
                            exemplars[relation] = []

                        # Add as exemplar (question, answer format)
                        exemplars[relation].append({
                            "question": example.get("question", ""),
                            "answer": example.get("answer", "")
                        })

            # Remove duplicates (same question-answer pairs)
            for relation in exemplars:
                seen = set()
                unique_exemplars = []
                for ex in exemplars[relation]:
                    key = (ex["question"], ex["answer"])
                    if key not in seen:
                        seen.add(key)
                        unique_exemplars.append(ex)
                exemplars[relation] = unique_exemplars

            logger.info(f"Loaded exemplars from dataset: {sum(len(v) for v in exemplars.values())} total exemplars across {len(exemplars)} relations")

            # Log exemplar counts per relation
            for relation, ex_list in sorted(exemplars.items()):
                if len(ex_list) > 0:
                    logger.info(f"  {relation}: {len(ex_list)} exemplars")

        except Exception as e:
            logger.warning(f"Failed to load exemplars from dataset: {e}. Using fallback exemplars.")
            exemplars = self._create_fallback_exemplars()

        # Ensure we have a default
        if "default" not in exemplars or len(exemplars["default"]) == 0:
            # Use first available relation as default
            if exemplars:
                first_relation = list(exemplars.keys())[0]
                exemplars["default"] = exemplars[first_relation]
            else:
                exemplars["default"] = self._create_fallback_exemplars()["P19"]

        # Merge self-pool exemplars on top — these override EQ-loaded ones for matching keys
        # (more semantically aligned for parquet-input rows).
        if self.self_exemplars:
            overridden = []
            added = []
            for key, pool in self.self_exemplars.items():
                if key in exemplars:
                    overridden.append((key, len(exemplars[key]), len(pool)))
                else:
                    added.append((key, len(pool)))
                exemplars[key] = pool
            logger.info(
                f"Self-pool merged: {len(added)} new keys, {len(overridden)} overridden, "
                f"default(all)={len(self.self_exemplars.get('default', []))}"
            )
            for key, n in sorted(added, key=lambda x: -x[1])[:10]:
                logger.info(f"  +{key}: {n} self-pool exemplars")

        return exemplars

    def _create_fallback_exemplars(self) -> Dict[str, List[Dict]]:
        """
        Create fallback few-shot exemplars if dataset loading fails.
        These are hardcoded examples for common relations.
        """
        exemplars = {
            "P19": [  # Place of birth
                {"question": "Where was Albert Einstein born?", "answer": "Ulm"},
                {"question": "Where was Marie Curie born?", "answer": "Warsaw"},
                {"question": "Where was Leonardo da Vinci born?", "answer": "Vinci"}
            ],
            "P20": [  # Place of death
                {"question": "Where did Albert Einstein die?", "answer": "Princeton"},
                {"question": "Where did Marie Curie die?", "answer": "Passy"},
                {"question": "Where did Leonardo da Vinci die?", "answer": "Amboise"}
            ],
            "P27": [  # Country of citizenship
                {"question": "What country was Albert Einstein a citizen of?", "answer": "Germany"},
                {"question": "What country was Marie Curie a citizen of?", "answer": "Poland"},
                {"question": "What country was Leonardo da Vinci a citizen of?", "answer": "Italy"}
            ],
            "P36": [  # Capital
                {"question": "What is the capital of France?", "answer": "Paris"},
                {"question": "What is the capital of Germany?", "answer": "Berlin"},
                {"question": "What is the capital of Italy?", "answer": "Rome"}
            ],
            "P37": [  # Official language
                {"question": "What is the official language of France?", "answer": "French"},
                {"question": "What is the official language of Germany?", "answer": "German"},
                {"question": "What is the official language of Italy?", "answer": "Italian"}
            ],
            "P38": [  # Currency
                {"question": "What is the currency of France?", "answer": "Euro"},
                {"question": "What is the currency of Germany?", "answer": "Euro"},
                {"question": "What is the currency of Italy?", "answer": "Euro"}
            ],
            "P39": [  # Position held
                {"question": "What position did Barack Obama hold?", "answer": "President of the United States"},
                {"question": "What position did Angela Merkel hold?", "answer": "Chancellor of Germany"},
                {"question": "What position did Emmanuel Macron hold?", "answer": "President of France"}
            ],
            "P106": [  # Occupation
                {"question": "What was Albert Einstein's occupation?", "answer": "Physicist"},
                {"question": "What was Marie Curie's occupation?", "answer": "Physicist"},
                {"question": "What was Leonardo da Vinci's occupation?", "answer": "Painter"}
            ],
            "P1082": [  # Population
                {"question": "What is the population of Paris?", "answer": "2,161,732"},
                {"question": "What is the population of Berlin?", "answer": "3,669,491"},
                {"question": "What is the population of Rome?", "answer": "2,873,494"}
            ],
            "P159": [  # Headquarters location
                {"question": "Where is the headquarters of Apple Inc. located?", "answer": "Cupertino"},
                {"question": "Where is the headquarters of Microsoft located?", "answer": "Redmond"},
                {"question": "Where is the headquarters of Google located?", "answer": "Mountain View"}
            ],
            "P170": [  # Creator
                {"question": "Who created the Mona Lisa?", "answer": "Leonardo da Vinci"},
                {"question": "Who created the Sistine Chapel ceiling?", "answer": "Michelangelo"},
                {"question": "Who created the Last Supper?", "answer": "Leonardo da Vinci"}
            ],
            "P127": [  # Owned by
                {"question": "Who owns the Mona Lisa?", "answer": "French Republic"},
                {"question": "Who owns the Sistine Chapel?", "answer": "Holy See"},
                {"question": "Who owns the Last Supper?", "answer": "Italian Republic"}
            ],
            "P112": [  # Founded by
                {"question": "Who founded Apple Inc.?", "answer": "Steve Jobs"},
                {"question": "Who founded Microsoft?", "answer": "Bill Gates"},
                {"question": "Who founded Google?", "answer": "Larry Page"}
            ]
        }

        # Add a default exemplar for unknown relations
        exemplars["default"] = exemplars["P19"]  # Use place of birth as default

        return exemplars

    def _get_exemplars_for_relation(self, relation: str) -> List[Dict]:
        """Get exemplars for a specific relation, with a tiered fallback.

        For composite OTHER keys like 'OTHER/SCIENCE_PHYS': try the exact key first; if the
        pool is too thin (fewer than num_exemplars_per_prompt + 1 — needed to survive
        exclude_question), fall back to the 'OTHER' umbrella, then to 'default'.
        """
        min_needed = self.num_exemplars_per_prompt + 1  # +1 so excluding the target still leaves enough
        pool = self.exemplars.get(relation, [])
        if len(pool) >= min_needed:
            return pool
        # Tier 2: composite OTHER → umbrella OTHER
        if "/" in relation:
            broader = relation.split("/", 1)[0]
            broader_pool = self.exemplars.get(broader, [])
            if len(broader_pool) >= min_needed:
                return broader_pool
        # Tier 3: default
        return self.exemplars.get("default", pool)

    def _create_prompt(self, question: str, relation: str, use_random_exemplars: bool = False, exclude_question: str = None) -> str:
        """
        Create a few-shot prompt for the given question and relation.

        Args:
            question: The question to answer
            relation: The relation type (e.g., "P19")
            use_random_exemplars: If True, randomly sample a subset of exemplars to increase confidence
                                  by testing across different few-shot contexts. Each call will sample
                                  DIFFERENT exemplars from the same relation.
            exclude_question: Optional question to exclude from exemplars (to avoid using the target question)
        """
        all_exemplars = self._get_exemplars_for_relation(relation)

        # Filter out the target question if provided (to avoid using it as an exemplar)
        if exclude_question:
            all_exemplars = [ex for ex in all_exemplars if ex["question"] != exclude_question]

        # If using random exemplars, sample a subset; otherwise use all
        if use_random_exemplars and len(all_exemplars) > self.num_exemplars_per_prompt:
            # Randomly sample different exemplars each time
            exemplars = random.sample(all_exemplars, min(self.num_exemplars_per_prompt, len(all_exemplars)))
        else:
            # Use all exemplars or up to num_exemplars_per_prompt
            exemplars = all_exemplars[:self.num_exemplars_per_prompt]

        # Build the prompt with exemplars
        prompt = "Answer the following questions:\n\n"

        for exemplar in exemplars:
            prompt += f"Q: {exemplar['question']}\n"
            prompt += f"A: {exemplar['answer']}\n\n"

        # Add the target question
        prompt += f"Q: {question}\n"
        prompt += "A:"

        return prompt

    def _generate_answer(self, prompt: str, max_new_tokens: int = 50) -> str:
        """Generate answer using the model with optimized inference."""
        try:
            # Tokenize with proper padding and truncation
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048,  # Reasonable max length
                padding=True
            ).to(self.device)

            # Use optimized generation settings
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,  # Deterministic for speed
                    temperature=None,  # Remove temperature warning
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,  # Enable KV cache
                    return_dict_in_generate=True,
                    output_scores=False,  # Don't compute scores for speed
                    output_hidden_states=False,  # Don't output hidden states
                    output_attentions=False,  # Don't output attention
                )

            # Decode only the new tokens
            generated_text = self.tokenizer.decode(
                outputs.sequences[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True
            ).strip()

            return generated_text

        except Exception as e:
            logger.error(f"Error in _generate_answer: {e}")
            return ""

    def approximate_pcorrect(self, question: str, expected_answer: str, relation: str = "P19") -> Tuple[float, float]:
        """
        Approximate P(correct) using SliCK methodology from the paper.

        Uses different few-shot exemplars for each sample to increase confidence in
        HighlyKnown and Unknown categories (as per paper methodology).

        Returns (greedy_correct, sampled_correct) where:
        - greedy_correct: P_Correct(q, a; M, T=0) - probability with greedy decoding
        - sampled_correct: P_Correct(q, a; M, T>0) - probability with temperature sampling

        Categories based on paper:
        - HighlyKnown: PCorrect(q, a; M, T=0) = 1
        - MaybeKnown: PCorrect(q, a; M, T=0) ∈ (0,1)
        - WeaklyKnown: PCorrect(q, a; M, T=0) = 0 ∧ PCorrect(q, a; M, T>0) > 0
        - Unknown: PCorrect(q, a; M, T≥0) = 0
        """
        try:
            # Greedy generation (T=0) - use multiple different few-shot prompts for confidence
            # Each sample uses DIFFERENT exemplars from the same relation
            greedy_correct_count = 0
            for _ in range(self.num_samples):
                prompt = self._create_prompt(question, relation, use_random_exemplars=True, exclude_question=question)
                greedy_answer = self._generate_answer(prompt, max_new_tokens=20)
                if self._is_correct(expected_answer, greedy_answer):
                    greedy_correct_count += 1
            # Consider correct if all samples are correct (high confidence)
            greedy_correct = 1.0 if greedy_correct_count == self.num_samples else (greedy_correct_count / self.num_samples)

            # Temperature sampling (T>0) - generate num_samples with different few-shot exemplars
            # Each sample uses DIFFERENT exemplars from the same relation
            sampled_correct = False
            for _ in range(self.num_samples):
                prompt = self._create_prompt(question, relation, use_random_exemplars=True, exclude_question=question)
                sampled_answer = self._generate_answer_with_temperature(prompt, max_new_tokens=20, temperature=0.7)
                if self._is_correct(expected_answer, sampled_answer):
                    sampled_correct = True
                    break

            # Log to wandb if available
            if self.use_wandb and wandb is not None:
                wandb.log({
                    "categorization/greedy_correct": float(greedy_correct),
                    "categorization/greedy_correct_count": greedy_correct_count,
                    "categorization/sampled_correct": float(sampled_correct),
                    "categorization/expected_answer": expected_answer
                })

            return float(greedy_correct), float(sampled_correct)

        except Exception as e:
            logger.error(f"Error in approximate_pcorrect: {e}")
            return 0.0, 0.0

    def _is_correct(self, expected: str, generated: str) -> bool:
        """
        Check if the generated answer matches the expected answer.
        Uses flexible matching to handle variations in formatting.
        """
        # Normalize both strings
        expected_norm = expected.lower().strip()
        generated_norm = generated.lower().strip()

        # Direct match
        if expected_norm == generated_norm:
            return True

        # Check if expected is contained in generated
        if expected_norm in generated_norm:
            return True

        # Check if generated is contained in expected
        if generated_norm in expected_norm:
            return True

        # Split into words and check overlap
        expected_words = set(expected_norm.split())
        generated_words = set(generated_norm.split())

        if len(expected_words) > 0 and len(generated_words) > 0:
            overlap = len(expected_words.intersection(generated_words))
            overlap_ratio = overlap / len(expected_words)
            if overlap_ratio >= 0.7:  # 70% word overlap
                return True

        return False

    def _partial_match(self, expected: str, generated: str) -> bool:
        """
        Check for partial match - more lenient than exact match.
        """
        expected = expected.strip().lower()
        generated = generated.strip().lower()

        # Check if expected answer is contained in generated text
        if expected in generated:
            return True

        # Check if generated text is contained in expected (for longer expected answers)
        if generated in expected and len(generated) > 2:
            return True

        # Check for word overlap (at least 60% of words match)
        expected_words = set(expected.split())
        generated_words = set(generated.split())

        if len(expected_words) > 0:
            overlap = len(expected_words & generated_words) / len(expected_words)
            return overlap >= 0.6

        return False

    def _validate_cache(self, cached_examples: List[Dict], current_examples: List[Dict]) -> bool:
        """
        Validate that cached examples match current examples.
        """
        if len(cached_examples) != len(current_examples):
            return False

        for cached, current in zip(cached_examples, current_examples):
            if (cached.get("question") != current.get("question") or
                cached.get("answer") != current.get("answer")):
                return False

        return True

    def load_entityquestions_dataset(self) -> Dict[str, List[Dict]]:
        """
        Load the ENTITYQUESTIONS dataset from local files.
        """
        logger.info(f"Loading ENTITYQUESTIONS dataset from {self.dataset_path}")

        result = {"train": [], "dev": [], "test": []}

        # Load from each split directory and normalize to unified schema
        for split in ["train", "dev", "test"]:
            split_dir = os.path.join(self.dataset_path, split)
            if not os.path.exists(split_dir):
                logger.warning(f"Split directory {split_dir} not found")
                continue

            # Load all property files for this split
            for filename in os.listdir(split_dir):
                if filename.endswith('.json'):
                    file_path = os.path.join(split_dir, filename)
                    property_code = filename.split('.')[0]  # e.g., P106
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)

                        # Convert to unified format expected by categorizer
                        converted = []
                        for ex in data:
                            question = ex.get("question", "")
                            answers = ex.get("answers", [])
                            answer = answers[0] if isinstance(answers, list) and len(answers) > 0 else ""
                            converted.append({
                                "question": question,
                                "answer": answer,
                                "relation": property_code,
                                "entity": ex.get("entity", ""),
                                "split": split
                            })

                        result[split].extend(converted)
                        logger.info(f"Loaded {len(converted)} examples from {filename} ({split}, {property_code})")
                    except Exception as e:
                        logger.error(f"Error loading {file_path}: {e}")

        logger.info(f"Total examples loaded: Train={len(result['train'])}, Dev={len(result['dev'])}, Test={len(result['test'])}")
        return result

    def categorize_dataset(self, examples: List[Dict], batch_size: int = 32) -> List[Dict]:
        """
        Categorize a list of examples using the SliCK method with optimized batching.
        """
        logger.info(f"Starting categorization of {len(examples)} examples with batch size {batch_size}")
        logger.info(f"📊 Configuration: num_samples={self.num_samples}, num_exemplars_per_prompt={self.num_exemplars_per_prompt}")

        # Log to wandb
        if self.use_wandb and wandb is not None:
            wandb.log({
                "categorization/total_examples": len(examples),
                "categorization/batch_size": batch_size,
                "categorization/num_samples": self.num_samples,
                "categorization/num_exemplars_per_prompt": self.num_exemplars_per_prompt
            })

        # Check for cache (only valid for current run - each run gets a unique cache file)
        if os.path.exists(self.cache_file) and not self.no_cache:
            logger.info(f"Found cache file for this run: {self.cache_file}")
            logger.info("💾 Cache is only valid for the current run (resume if interrupted)")
            try:
                with open(self.cache_file, 'r') as f:
                    cached_data = json.load(f)

                # Validate cache
                if len(cached_data) == len(examples):
                    logger.info("✅ Using cached results from current run")
                    return cached_data
                else:
                    logger.info("❌ Cache validation failed (example count mismatch), recomputing")
            except Exception as e:
                logger.warning(f"Cache loading failed: {e}")
        elif self.no_cache:
            logger.info("🔄 Cache disabled, recomputing everything")
        else:
            logger.info(f"🆕 Starting fresh run (cache file: {self.cache_file})")

        # Process examples in batches for better performance
        categorized = []

        # Use larger batch size for processing (not generation)
        processing_batch_size = min(batch_size * 4, 512)  # Larger batches for processing

        # Track statistics for logging
        total_greedy_samples = 0
        total_temp_samples = 0
        greedy_start_time = time.time()

        for i in tqdm(range(0, len(examples), processing_batch_size), desc="Categorizing examples"):
            batch_examples = examples[i:i + processing_batch_size]

            # Prepare prompts (num_samples greedy templates per example)
            prompts: List[str] = []
            meta: List[Tuple[str, str, str, Dict]] = []  # (expected_answer, relation, question, example)
            variant_idx: List[int] = []  # track which variant for regrouping

            def build_variants(q: str, r: str) -> List[str]:
                # Use different few-shot exemplars for each variant to increase confidence
                # Each variant samples DIFFERENT exemplars from the same relation
                # Generate num_samples variants (not hardcoded 3)
                variants = []
                for _ in range(self.num_samples):
                    variants.append(self._create_prompt(q, r, use_random_exemplars=True, exclude_question=q))
                return variants

            for example in batch_examples:
                try:
                    question = example["question"]
                    expected_answer = example["answer"]
                    relation = example["relation"]
                    variants = build_variants(question, relation)
                    for vi, p in enumerate(variants):
                        prompts.append(p)
                        meta.append((expected_answer, relation, question, example))
                        variant_idx.append(vi)
                except Exception as e:
                    logger.error(f"Prompt prep error: {e}")
                    # add num_samples empty placeholders to keep alignment
                    for vi in range(self.num_samples):
                        prompts.append("")
                        meta.append(("", "", "", example))
                        variant_idx.append(vi)

            # Batched greedy generation for all variants
            logger.debug(f"Generating {len(prompts)} greedy samples (batch {i//processing_batch_size + 1})")
            generated_answers = self._batch_generate_answers(prompts, max_new_tokens=20)
            total_greedy_samples += len(prompts)

            # Regroup answers by example (num_samples per example)
            regrouped: List[List[str]] = []
            for j in range(0, len(generated_answers), self.num_samples):
                regrouped.append(generated_answers[j:j+self.num_samples])

            batch_results = []

            # First pass: decide from greedy; collect those needing sampling
            need_sampling_indices: List[int] = []
            expected_list: List[str] = []
            greedy_stats = {"HighlyKnown": 0, "MaybeKnown": 0, "needs_sampling": 0}

            for ex_i, (example, answers_list) in enumerate(zip(batch_examples, regrouped)):
                expected = example["answer"]
                greedy_hits = sum(1 for a in answers_list if self._is_correct(expected, a))

                # Log first example in batch for debugging
                if ex_i == 0 and i == 0:
                    logger.info(f"📝 Example 0: question='{example['question'][:50]}...', expected='{example['answer']}'")
                    logger.info(f"   Greedy hits: {greedy_hits}/{self.num_samples}")
                    logger.info(f"   Generated answers: {answers_list[:3]}..." if len(answers_list) > 3 else f"   Generated answers: {answers_list}")

                if greedy_hits == self.num_samples:
                    category = "HighlyKnown"
                    greedy_stats["HighlyKnown"] += 1
                elif 1 <= greedy_hits < self.num_samples:
                    category = "MaybeKnown"
                    greedy_stats["MaybeKnown"] += 1
                else:
                    # mark for sampling check
                    need_sampling_indices.append(ex_i)
                    expected_list.append(expected)
                    category = None  # decide later
                    greedy_stats["needs_sampling"] += 1

                batch_results.append({**example, "category": category} if category else None)

            # Log batch statistics
            if i == 0 or (i // processing_batch_size) % 10 == 0:
                logger.info(f"Batch {i//processing_batch_size + 1} greedy stats: {greedy_stats}")

            # Sampling only for those with zero greedy hits
            if need_sampling_indices:
                sample_prompts: List[str] = []
                sample_meta_idx: List[int] = []
                temp_start_time = time.time()

                for idx_local in need_sampling_indices:
                    ex = batch_examples[idx_local]
                    q, r = ex["question"], ex["relation"]
                    # Generate num_samples sampled prompts with DIFFERENT few-shot exemplars each time
                    # Each sample uses different exemplars from the same relation (same relation, different questions)
                    # This increases confidence in Unknown category (as per paper methodology)
                    for _ in range(self.num_samples):
                        sample_prompts.append(self._create_prompt(q, r, use_random_exemplars=True, exclude_question=q))
                        sample_meta_idx.append(idx_local)

                logger.debug(f"Generating {len(sample_prompts)} temperature samples for {len(need_sampling_indices)} examples needing sampling")
                sampled_answers = self._batch_generate_answers_with_temperature(sample_prompts, max_new_tokens=20, temperature=0.7)
                total_temp_samples += len(sample_prompts)
                temp_time = time.time() - temp_start_time

                # Decide per example if any sample hit
                any_hit = {idx_local: False for idx_local in need_sampling_indices}
                hit_counts = {idx_local: 0 for idx_local in need_sampling_indices}

                for ans, idx_local in zip(sampled_answers, sample_meta_idx):
                    if self._is_correct(batch_examples[idx_local]["answer"], ans):
                        any_hit[idx_local] = True
                        hit_counts[idx_local] += 1

                # Log first example needing sampling for debugging
                if need_sampling_indices and i == 0:
                    first_idx = need_sampling_indices[0]
                    logger.info(f"📝 Example needing sampling: question='{batch_examples[first_idx]['question'][:50]}...'")
                    logger.info(f"   Temperature hits: {hit_counts[first_idx]}/{self.num_samples}")
                    logger.info(f"   Generated answers: {sampled_answers[:self.num_samples]}")

                weak_count = 0
                unknown_count = 0
                for idx_local in need_sampling_indices:
                    category = "WeaklyKnown" if any_hit[idx_local] else "Unknown"
                    if category == "WeaklyKnown":
                        weak_count += 1
                    else:
                        unknown_count += 1
                    batch_results[idx_local] = {**batch_examples[idx_local], "category": category}

                if i == 0 or (i // processing_batch_size) % 10 == 0:
                    logger.info(f"Batch {i//processing_batch_size + 1} temp sampling: WeaklyKnown={weak_count}, Unknown={unknown_count}, time={temp_time:.2f}s")

            # Fill any None (safety)
            for k in range(len(batch_results)):
                if batch_results[k] is None:
                    batch_results[k] = {**batch_examples[k], "category": "Unknown"}

            categorized.extend(batch_results)

            # Save intermediate results to cache
            try:
                with open(self.cache_file, 'w') as f:
                    json.dump(categorized, f, indent=2)
            except Exception as e:
                logger.warning(f"Failed to save cache: {e}")

        greedy_time = time.time() - greedy_start_time

        logger.info(f"✅ Categorization completed for {len(categorized)} examples")
        logger.info(f"📊 Generation Statistics:")
        logger.info(f"   - Total greedy samples generated: {total_greedy_samples:,} ({total_greedy_samples / len(examples):.1f} per example)")
        logger.info(f"   - Total temperature samples generated: {total_temp_samples:,} ({total_temp_samples / len(examples):.1f} per example)")
        logger.info(f"   - Total generation time: {greedy_time:.2f}s")
        logger.info(f"   - Average time per example: {greedy_time / len(examples):.3f}s")

        # Calculate category distribution
        categories = {}
        for item in categorized:
            cat = item["category"]
            categories[cat] = categories.get(cat, 0) + 1

        total = len(categorized)
        logger.info(f"📈 Category Distribution (num_samples={self.num_samples}):")
        for cat in ["HighlyKnown", "MaybeKnown", "WeaklyKnown", "Unknown"]:
            count = categories.get(cat, 0)
            percentage = (count / total) * 100 if total > 0 else 0
            logger.info(f"   - {cat}: {count:,} examples ({percentage:.1f}%)")

        # Log final results to wandb
        if self.use_wandb and wandb is not None:
            for cat, count in categories.items():
                percentage = (count / total) * 100
                wandb.log({
                    f"results/{cat}_count": count,
                    f"results/{cat}_percentage": percentage
                })

            wandb.log({
                "results/total_examples": total,
                "results/total_greedy_samples": total_greedy_samples,
                "results/total_temp_samples": total_temp_samples,
                "results/generation_time": greedy_time,
                "results/num_samples": self.num_samples,
                "results/category_distribution": wandb.Table(
                    columns=["Category", "Count", "Percentage"],
                    data=[[cat, count, f"{percentage:.1f}%"] for cat, count in categories.items()]
                )
            })

        return categorized

    def _get_free_cuda_memory_gb(self) -> float:
        """Return free CUDA memory in GB (0.0 if not CUDA)."""
        try:
            if self.device != "cuda" or not torch.cuda.is_available():
                return 0.0
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            return free_bytes / (1024 ** 3)
        except Exception:
            return 0.0

    def _select_initial_gen_batch_size(self) -> int:
        """Select an initial generation batch size based on model size and free memory."""
        model_name_lower = self.model_name.lower()
        free_gb = self._get_free_cuda_memory_gb()

        # Base by model size (heuristic)
        if any(x in model_name_lower for x in ["0.5b", "500m", "600m"]):
            base = 1024
        elif any(x in model_name_lower for x in ["1.5b", "2b"]):
            base = 512
        elif any(x in model_name_lower for x in ["3b", "4b"]):
            base = 256
        elif any(x in model_name_lower for x in ["7b", "8b"]):
            base = 128
        elif any(x in model_name_lower for x in ["14b", "13b", "12b"]):
            base = 64
        else:
            base = 128

        # Adjust by free memory
        if free_gb >= 40:
            multiplier = 2
        elif free_gb >= 20:
            multiplier = 1
        elif free_gb >= 10:
            multiplier = 0.5
        else:
            multiplier = 0.25

        batch = int(max(8, min(1024, base * multiplier)))
        return batch

    def _batch_generate_answers(self, prompts: List[str], max_new_tokens: int = 20, initial_batch_size: Optional[int] = None) -> List[str]:
        """Generate answers for a list of prompts using adaptive batched inference with greedy decoding."""
        if not prompts:
            return []

        answers: List[str] = []
        current_bs = initial_batch_size or self._select_initial_gen_batch_size()
        idx = 0

        while idx < len(prompts):
            bs = max(1, min(current_bs, len(prompts) - idx))
            batch_prompts = prompts[idx: idx + bs]

            try:
                # Tokenize batch
                inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                    max_length=2048
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                input_lengths = [int((row != self.tokenizer.pad_token_id).sum().item()) for row in inputs["input_ids"]]

                with torch.inference_mode():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,  # Greedy decoding
                        temperature=None,
                        pad_token_id=self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        use_cache=True,
                        return_dict_in_generate=True,
                        output_scores=False,
                        output_hidden_states=False,
                        output_attentions=False,
                    )

                seqs = outputs.sequences
                for b in range(seqs.size(0)):
                    start = input_lengths[b]
                    text = self.tokenizer.decode(seqs[b][start:], skip_special_tokens=True).strip()
                    answers.append(text)

                # If success, try to gently grow batch size for next chunk
                if self.device == "cuda":
                    current_bs = min(1024, int(current_bs * 1.2))
                idx += bs
            except RuntimeError as e:
                # Adaptive backoff on CUDA OOM
                if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                    torch.cuda.empty_cache()
                    current_bs = max(1, current_bs // 2)
                    if current_bs <= 1:
                        # Fallback to single example to make progress
                        current_bs = 1
                    continue
                else:
                    logger.error(f"Generation error: {e}")
                    # Append empty strings for this batch to keep alignment
                    answers.extend([""] * bs)
                    idx += bs
            except Exception as e:
                logger.error(f"Unexpected generation error: {e}")
                answers.extend([""] * bs)
                idx += bs

        return answers

    def _batch_generate_answers_with_temperature(self, prompts: List[str], max_new_tokens: int = 20, temperature: float = 0.7, initial_batch_size: Optional[int] = None) -> List[str]:
        """Generate answers for a list of prompts using adaptive batched inference with temperature sampling."""
        if not prompts:
            return []

        answers: List[str] = []
        current_bs = initial_batch_size or self._select_initial_gen_batch_size()
        idx = 0

        while idx < len(prompts):
            bs = max(1, min(current_bs, len(prompts) - idx))
            batch_prompts = prompts[idx: idx + bs]

            try:
                # Tokenize batch
                inputs = self.tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                input_lengths = [int((row != self.tokenizer.pad_token_id).sum().item()) for row in inputs["input_ids"]]

                with torch.inference_mode():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,  # Temperature sampling
                        temperature=temperature,
                        pad_token_id=self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        use_cache=True,
                        return_dict_in_generate=True,
                        output_scores=False,
                        output_hidden_states=False,
                        output_attentions=False,
                    )

                seqs = outputs.sequences
                for b in range(seqs.size(0)):
                    start = input_lengths[b]
                    text = self.tokenizer.decode(seqs[b][start:], skip_special_tokens=True).strip()
                    answers.append(text)

                # If success, try to gently grow batch size for next chunk
                if self.device == "cuda":
                    current_bs = min(1024, int(current_bs * 1.2))
                idx += bs
            except RuntimeError as e:
                # Adaptive backoff on CUDA OOM
                if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                    torch.cuda.empty_cache()
                    current_bs = max(1, current_bs // 2)
                    if current_bs <= 1:
                        # Fallback to single example to make progress
                        current_bs = 1
                    continue
                else:
                    logger.error(f"Temperature sampling generation error: {e}")
                    # Append empty strings for this batch to keep alignment
                    answers.extend([""] * bs)
                    idx += bs
            except Exception as e:
                logger.error(f"Unexpected temperature sampling error: {e}")
                answers.extend([""] * bs)
                idx += bs

        return answers

    def _match_score(self, expected: str, generated: str) -> float:
        """Return a 0..1 score reflecting how well generated matches expected (fast heuristic)."""
        expected_norm = expected.lower().strip()
        generated_norm = generated.lower().strip()
        if not expected_norm or not generated_norm:
            return 0.0

        # Exact
        if expected_norm == generated_norm:
            return 1.0

        # Substring relations boost
        if expected_norm in generated_norm:
            return 0.9
        if generated_norm in expected_norm:
            return 0.85

        # Word overlap
        expected_words = set(expected_norm.split())
        generated_words = set(generated_norm.split())
        if not expected_words:
            return 0.0
        overlap = len(expected_words.intersection(generated_words))
        overlap_ratio = overlap / max(1, len(expected_words))
        return float(overlap_ratio)

    def _generate_answer_with_temperature(self, prompt: str, max_new_tokens: int = 20, temperature: float = 0.7) -> str:
        """Generate answer using temperature sampling."""
        try:
            # Tokenize with proper padding and truncation
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
                padding=True
            ).to(self.device)

            # Use temperature sampling
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                do_sample=True,
                    temperature=temperature,
                    pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
                    return_dict_in_generate=True,
                    output_scores=False,
                    output_hidden_states=False,
                    output_attentions=False,
                )

            # Decode only the new tokens
            generated_text = self.tokenizer.decode(
                outputs.sequences[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True
            ).strip()

            return generated_text

        except Exception as e:
            logger.error(f"Error in _generate_answer_with_temperature: {e}")
            return ""

def _composite_relation_key(relation: str, other_category: str) -> str:
    """Compose the relation key used for both classification and self-pool exemplar bucketing.

    For OTHER rows, fold the sub-category into the key (e.g. 'OTHER/TECHNOLOGY') so the
    exemplar pool stays semantically close. Other relations (P38, P50, ...) keep their raw key.
    """
    rel = (relation or "").strip() or "UNK"
    sub = (other_category or "").strip()
    if rel.upper() == "OTHER" and sub:
        return f"OTHER/{sub}"
    return rel


def load_qa_parquet_as_examples(
    parquet_path: str,
    question_col: str = "eq_question",
    answer_col: str = "eq_answer",
    relation_col: str = "wikidata_relation",
    skip_col: str = "eq_skipped",
    other_category_col: str = "other_category",
) -> List[Dict]:
    """Load a parquet with pre-built QA rows and convert to the {question, answer, relation, entity, split}
    schema that categorize_dataset expects. Rows where skip_col is True (or column missing) are excluded.

    Uses _composite_relation_key so OTHER rows get 'OTHER/<sub-category>' as their relation —
    matching the bucketing that build_self_exemplars uses for the few-shot pool.
    """
    logger.info(f"Loading QA parquet for SliCK categorization: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    logger.info(f"  total rows in parquet: {len(df)}")
    if skip_col in df.columns:
        before = len(df)
        df = df[df[skip_col] == False]
        logger.info(f"  filtered by {skip_col}==False: {before} -> {len(df)}")
    # Drop rows missing question/answer.
    before = len(df)
    df = df[df[question_col].astype(str).str.strip().ne("") & df[answer_col].astype(str).str.strip().ne("")]
    logger.info(f"  after dropping empty question/answer: {before} -> {len(df)}")

    has_subcat = other_category_col in df.columns

    # SliCK-reserved keys we set explicitly (don't let source columns clobber them).
    _reserved = {"question", "answer", "relation", "entity", "split"}

    examples: List[Dict] = []
    for rec in df.to_dict("records"):
        rel_raw = str(rec.get(relation_col, "")).strip() or "UNK"
        sub_raw = str(rec.get(other_category_col, "") or "").strip() if has_subcat else ""
        # Preserve every source column so the downstream SliCK output still has them
        # (instruction, input, output, has_factual_knowledge, eq_question, eq_answer,
        # wikidata_relation, other_category, alpaca_index, ...). Reserved SliCK keys
        # override any same-named source column.
        ex = {k: v for k, v in rec.items() if k not in _reserved}
        ex.update({
            "question": str(rec.get(question_col, "")).strip(),
            "answer":   str(rec.get(answer_col, "")).strip(),
            "relation": _composite_relation_key(rel_raw, sub_raw),
            "entity":   str(rec.get("entity", "") or ""),
            "split":    "train",  # single-split synthetic dataset
        })
        examples.append(ex)
    logger.info(
        f"  built {len(examples)} examples for categorization "
        f"(preserving {len(set(df.columns) - _reserved)} source columns on each row)"
    )
    return examples


def build_self_exemplars(examples: List[Dict]) -> Dict[str, List[Dict]]:
    """Bucket parquet examples by relation key for self-pool few-shot.

    Also builds umbrella buckets:
      - All 'OTHER/<sub>' rows are additionally pooled under 'OTHER' as a broader fallback.
      - A 'default' bucket pools everything (used when even the broader OTHER pool misses).
    """
    by_key: Dict[str, List[Dict]] = defaultdict(list)
    other_umbrella: List[Dict] = []
    all_qa: List[Dict] = []
    for ex in examples:
        rel = ex.get("relation", "default")
        qa = {"question": ex.get("question", ""), "answer": ex.get("answer", "")}
        if not qa["question"] or not qa["answer"]:
            continue
        by_key[rel].append(qa)
        all_qa.append(qa)
        if rel.startswith("OTHER/"):
            other_umbrella.append(qa)
    by_key["OTHER"] = other_umbrella or by_key.get("OTHER", [])
    by_key["default"] = all_qa
    logger.info(
        f"Built self-pool exemplars: {len(by_key)} keys, "
        f"OTHER umbrella={len(other_umbrella)}, default(all)={len(all_qa)}"
    )
    return dict(by_key)


def process_multiple_models(models: List[str], dataset_path: str, output_dir: str,
                          batch_size: int = 32, max_examples: Optional[int] = None,
                          test_mode: bool = False, fast_mode: bool = False,
                          use_wandb: bool = False, wandb_project: str = "slick-categorization",
                          no_cache: bool = False, num_samples: int = 5, num_exemplars_per_prompt: int = 3,
                          input_parquet: Optional[str] = None,
                          question_col: str = "eq_question",
                          answer_col: str = "eq_answer",
                          relation_col: str = "wikidata_relation",
                          skip_col: str = "eq_skipped",
                          other_category_col: str = "other_category",
                          file_name: Optional[str] = None):
    """
    Process multiple models sequentially with memory cleanup between each.
    Each run gets a unique cache ID so old caches aren't reused between runs,
    but caching is still useful for resuming if a run is interrupted.
    """
    # Generate a unique run ID for this multi-model run
    # This ensures each run gets fresh caches, but allows resuming within the same run
    run_id = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
    logger.info(f"🚀 Starting multi-model processing for {len(models)} models (run ID: {run_id})")

    # Initialize wandb for multi-model run
    if use_wandb and wandb is not None:
        try:
            wandb.init(
                project=wandb_project,
                name=f"slick-multi-model-{len(models)}-models",
                config={
                    "models": models,
                    "dataset_path": dataset_path,
                    "output_dir": output_dir,
                    "batch_size": batch_size,
                    "max_examples": max_examples,
                    "test_mode": test_mode,
                    "fast_mode": fast_mode,
                    "num_samples": num_samples,
                    "num_exemplars_per_prompt": num_exemplars_per_prompt
                }
            )
            logger.info(f"✅ Multi-model wandb initialized: project={wandb_project}, run={wandb.run.name}")
        except Exception as e:
            logger.warning(f"Failed to initialize multi-model wandb: {e}")
            use_wandb = False

    # Load dataset once — either from a pre-built QA parquet or the EQ JSON splits.
    self_exemplars: Optional[Dict[str, List[Dict]]] = None
    if input_parquet:
        logger.info(f"Using --input_parquet ({input_parquet}); skipping ENTITYQUESTIONS JSON load.")
        all_examples = load_qa_parquet_as_examples(
            input_parquet,
            question_col=question_col,
            answer_col=answer_col,
            relation_col=relation_col,
            skip_col=skip_col,
            other_category_col=other_category_col,
        )
        # Build self-pool exemplars from the same examples — far more aligned than EQ
        # exemplars for OTHER / non-EQ-relation rows. Each row's own question is excluded
        # at prompt-build time (exclude_question= argument to _create_prompt).
        self_exemplars = build_self_exemplars(all_examples)
    else:
        logger.info("Loading ENTITYQUESTIONS dataset...")
        temp_categorizer = SliCKCategorizer(
            model_name=models[0],  # Temporary model for dataset loading
            dataset_path=dataset_path,
            output_dir=output_dir,
            use_wandb=False  # Don't initialize wandb for temp categorizer
        )
        dataset = temp_categorizer.load_entityquestions_dataset()
        temp_categorizer.cleanup_memory()

        # Determine examples to process - combine all splits
        all_examples = []
        for split in ["train", "dev", "test"]:
            if split in dataset and dataset[split]:
                all_examples.extend(dataset[split])
                logger.info(f"Added {len(dataset[split])} examples from {split} split")

    if test_mode:
        examples_to_process = all_examples[:50]
        logger.info("Running in test mode with 50 examples from all splits")
    elif max_examples:
        examples_to_process = all_examples[:max_examples]
        logger.info(f"Processing {max_examples} examples from all splits")
    else:
        examples_to_process = all_examples
        logger.info(f"Processing full dataset ({len(examples_to_process)} examples from all splits)")

    # Process each model
    all_results = []

    for i, model_name in enumerate(models, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing model {i}/{len(models)}: {model_name}")
        logger.info(f"{'='*60}")

        try:
            # Create categorizer for this model
            # Share the same run_id across all models so they're part of the same run
            categorizer = SliCKCategorizer(
                model_name=model_name,
                dataset_path=dataset_path,
                output_dir=output_dir,
                use_wandb=use_wandb,
                wandb_project=wandb_project,
                wandb_run_name=f"{model_name.replace('/', '-')}-{i}",
                no_cache=no_cache, # Pass no_cache flag
                num_samples=num_samples, # Pass num_samples flag
                num_exemplars_per_prompt=num_exemplars_per_prompt, # Pass num_exemplars_per_prompt flag
                cache_run_id=run_id,  # Use the same run ID for all models in this run
                self_exemplars=self_exemplars,  # parquet-mode self-pool (None in EQ mode)
            )

            # Apply fast mode optimizations
            current_batch_size = max(batch_size, 256) if fast_mode else batch_size  # Increased from 128 to 256
            if fast_mode:
                logger.info(f"🚄 Fast mode enabled with batch size {current_batch_size}")

            # Categorize examples
            categorized = categorizer.categorize_dataset(examples_to_process, batch_size=current_batch_size)

            # Add model-specific category column with cleaner naming
            # Convert "Qwen/Qwen2.5-0.5B" to "category_Qwen2.5-0.5B"
            model_short_name = model_name.split('/')[-1]  # Get the last part after /
            category_column = f"category_{model_short_name}"

            for item in categorized:
                item[category_column] = item.pop("category")  # Move category to model-specific column

            all_results.append({
                'model': model_name,
                'model_short_name': model_short_name,
                'category_column': category_column,
                'data': categorized
            })

            # Show results for this model
            categories = {}
            for item in categorized:
                cat = item[category_column]
                categories[cat] = categories.get(cat, 0) + 1

            logger.info(f"=== RESULTS FOR {model_name} ===")
            total = len(categorized)
            for cat, count in sorted(categories.items()):
                percentage = (count / total) * 100
                logger.info(f"  {cat}: {count:,} examples ({percentage:.1f}%)")

            # Log to wandb
            if use_wandb and wandb is not None:
                for cat, count in categories.items():
                    percentage = (count / total) * 100
                    wandb.log({
                        f"model_{i}/{cat}_count": count,
                        f"model_{i}/{cat}_percentage": percentage,
                        f"model_{i}/model_name": model_name,
                        f"model_{i}/total_examples": total
                    })

            # Clean up memory
            categorizer.cleanup_memory()

        except Exception as e:
            logger.error(f"❌ Error processing model {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Combine all results into a single dataset
    if all_results:
        logger.info(f"\n{'='*60}")
        logger.info("Combining results from all models...")
        logger.info(f"{'='*60}")

        # Start with the first model's data
        combined_data = all_results[0]['data']

        # Add category columns from other models
        for result in all_results[1:]:
            model_data = {item['question']: item for item in result['data']}

            for item in combined_data:
                if item['question'] in model_data:
                    item[result['category_column']] = model_data[item['question']][result['category_column']]
                else:
                    item[result['category_column']] = "Unknown"  # Fallback

        # Save as parquet
        out_name = file_name or "categorized_entityquestions_all_splits.parquet"
        output_file = os.path.join(output_dir, out_name)
        logger.info(f"Saving combined dataset to {output_file}")

        df = pd.DataFrame(combined_data)
        df.to_parquet(output_file, index=False)

        # Show final summary
        logger.info(f"\n{'='*60}")
        logger.info("FINAL SUMMARY")
        logger.info(f"{'='*60}")

        for result in all_results:
            model_name = result['model']
            category_column = result['category_column']

            categories = {}
            for item in result['data']:
                cat = item[category_column]
                categories[cat] = categories.get(cat, 0) + 1

            logger.info(f"\n{model_name}:")
            total = len(result['data'])
            for cat, count in sorted(categories.items()):
                percentage = (count / total) * 100
                logger.info(f"  {cat}: {count:,} examples ({percentage:.1f}%)")

        # Log final summary to wandb
        if use_wandb and wandb is not None:
            wandb.log({
                "final/total_models_processed": len(all_results),
                "final/dataset_shape": df.shape,
                "final/output_file": output_file,
                "final/columns": list(df.columns)
            })

            # Create a summary table
            summary_data = []
            for result in all_results:
                model_name = result['model']
                category_column = result['category_column']
                categories = {}
                for item in result['data']:
                    cat = item[category_column]
                    categories[cat] = categories.get(cat, 0) + 1

                for cat, count in categories.items():
                    percentage = (count / len(result['data'])) * 100
                    summary_data.append([model_name, cat, count, f"{percentage:.1f}%"])

            wandb.log({
                "final/summary_table": wandb.Table(
                    columns=["Model", "Category", "Count", "Percentage"],
                    data=summary_data
                )
            })

        logger.info(f"\n✅ Multi-model processing completed!")
        logger.info(f"Combined dataset saved to: {output_file}")
        logger.info(f"Dataset shape: {df.shape}")
        logger.info(f"Columns: {list(df.columns)}")

        return output_file
    else:
        logger.error("❌ No models were processed successfully")
        return None

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="SliCK Dataset Categorization")

    parser.add_argument(
        "--models", "--model_name",
        dest="models",
        nargs='+',
        default=["Qwen/Qwen2.5-1.5B"],
        help="One or more HuggingFace model names to categorize for (default: Qwen/Qwen2.5-1.5B). "
             "--model_name is accepted as an alias."
    )

    parser.add_argument(
        "--dataset_path",
        type=str,
        default="./data/entityquestions",
        help="Path to ENTITYQUESTIONS dataset directory"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./data/categorized",
        help="Output directory for categorized datasets"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for processing (default: 32)"
    )

    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Maximum number of examples to process (default: all)"
    )

    parser.add_argument(
        "--test_mode",
        action="store_true",
        help="Run in test mode with only 50 examples"
    )

    parser.add_argument(
        "--fast_mode",
        action="store_true",
        help="Enable fast mode with larger batches and reduced sampling for maximum speed"
    )

    parser.add_argument(
        "--quiet_logging",
        action="store_true",
        help="Reduce logging verbosity to save disk space"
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
        default="slick-categorization",
        help="Wandb project name (default: slick-categorization)"
    )

    parser.add_argument(
        "--no_cache",
        action="store_true",
        help="Ignore existing cache files and recompute everything"
    )

    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples to generate for temperature sampling in SLiCK (default: 5)"
    )

    parser.add_argument(
        "--num_exemplars_per_prompt",
        type=int,
        default=3,
        help="Number of few-shot exemplars to use per prompt. Different exemplars are sampled for each sample to increase confidence in HighlyKnown/Unknown (default: 3)"
    )

    # Input/output overrides — needed when categorizing a pre-built QA parquet (e.g. the
    # EQ-style QA pairs extracted from Alpaca) instead of the ENTITYQUESTIONS JSON splits.
    parser.add_argument(
        "--input_parquet",
        type=str,
        default=None,
        help=(
            "Path to a parquet with pre-built QA rows to categorize (e.g. alpaca_eq_qa_full.parquet). "
            "When set, --dataset_path JSON loading is skipped. Column names default to "
            "eq_question / eq_answer / wikidata_relation / eq_skipped — override via the --*_col flags."
        ),
    )
    parser.add_argument("--question_col", type=str, default="eq_question",
                        help="Column in --input_parquet to use as the question.")
    parser.add_argument("--answer_col", type=str, default="eq_answer",
                        help="Column in --input_parquet to use as the gold answer.")
    parser.add_argument("--relation_col", type=str, default="wikidata_relation",
                        help="Column with the relation label (used for stratified exemplar fallback).")
    parser.add_argument("--skip_col", type=str, default="eq_skipped",
                        help="Boolean column; rows where this is True are excluded from SliCK categorization.")
    parser.add_argument(
        "--other_category_col", type=str, default="other_category",
        help=(
            "Column with the secondary OTHER sub-category (e.g. TECHNOLOGY, SCIENCE_PHYS). "
            "Used to build a finer self-pool exemplar bucket for OTHER rows."
        ),
    )
    parser.add_argument(
        "--file_name",
        type=str,
        default=None,
        help="Output parquet filename (placed under --output_dir). Default: categorized_entityquestions_all_splits.parquet",
    )

    return parser.parse_args()

def main():
    """
    Main function to run SliCK categorization with command line arguments.
    """
    # Parse arguments
    args = parse_arguments()

    logger.info("Starting SliCK Multi-Model Categorization System")
    logger.info(f"Models: {args.models}")
    logger.info(f"Dataset path: {args.dataset_path}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("🚀 Optimizations enabled: bfloat16/float16, eval mode, inference_mode, KV caching, batch processing")

    # Process multiple models
    output_file = process_multiple_models(
        models=args.models,
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_examples=args.max_examples,
        test_mode=args.test_mode,
        fast_mode=args.fast_mode,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        no_cache=args.no_cache, # Pass no_cache flag
        num_samples=args.num_samples, # Pass num_samples flag
        num_exemplars_per_prompt=args.num_exemplars_per_prompt, # Pass num_exemplars_per_prompt flag
        input_parquet=getattr(args, 'input_parquet', None),
        question_col=getattr(args, 'question_col', 'eq_question'),
        answer_col=getattr(args, 'answer_col', 'eq_answer'),
        relation_col=getattr(args, 'relation_col', 'wikidata_relation'),
        skip_col=getattr(args, 'skip_col', 'eq_skipped'),
        other_category_col=getattr(args, 'other_category_col', 'other_category'),
        file_name=getattr(args, 'file_name', None),
    )

    if output_file:
        logger.info("\n🎉 SliCK multi-model categorization completed successfully!")
        logger.info("The categorized dataset is ready for the hallucination experiment!")
    else:
        logger.error("\n❌ SliCK categorization failed!")

if __name__ == "__main__":
    main()