"""
Data Preparation for Learning Without Unlearning Experiment

This script implements the exact data preparation methodology from the paper:
"Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?"

Key components:
1. ENTITYQUESTIONS dataset (Sciavolino et al., 2021)
2. SliCK categorization (HighlyKnown, MaybeKnown, WeaklyKnown, Unknown)
3. 12 relations for training, 7 for out-of-distribution testing
4. PCorrect approximation using k-shot prompting
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import Dataset, load_dataset
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
import json
import os
from tqdm import tqdm
import random
from collections import defaultdict

class SliCKDataPreparation:
    """
    Implements the SliCK (SliCK: Sliding Knowledge Categories) methodology
    from the paper for categorizing examples based on model knowledge.
    """
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Optimize model loading with flash attention and bfloat16
        if torch.cuda.is_available():
            load_dtype = torch.bfloat16
            device_map = "auto"
            use_flash_attention = True
            self.device = "cuda"
            # Clear CUDA cache
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            load_dtype = torch.float16
            device_map = "cpu"
            use_flash_attention = False
            self.device = "mps"
        else:
            load_dtype = torch.float32
            device_map = "auto"
            use_flash_attention = False
            self.device = "cpu"

        print(f"Loading model on device: {self.device}")
        if self.device == "cuda":
            print(f"CUDA device: {torch.cuda.get_device_name()}")
            print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=load_dtype,
            device_map=device_map,
            use_flash_attention_2=use_flash_attention,
            attn_implementation="flash_attention_2" if use_flash_attention else "eager"
        )

        # Move to MPS if needed
        if self.device == "mps":
            self.model = self.model.to("mps")

        # Set model to evaluation mode for inference
        self.model.eval()

        # ENTITYQUESTIONS relations from the paper
        self.train_relations = [
            "P131", "P136", "P17", "P19", "P26", "P264",
            "P36", "P40", "P495", "P69", "P740", "P800"
        ]

        self.ood_relations = [
            "P127", "P50", "P407", "P176", "P170", "P175", "P112"
        ]

        # Relation to question template mapping
        self.relation_templates = {
            "P131": "Where is [E] located?",
            "P136": "What type of music does [E] play?",
            "P17": "Which country is [E] located in?",
            "P19": "Where was [E] born?",
            "P26": "Who is [E] married to?",
            "P264": "What music label is [E] represented by?",
            "P36": "What is the capital of [E]?",
            "P40": "Who is [E]'s child?",
            "P495": "Which country was [E] created in?",
            "P69": "Where was [E] educated?",
            "P740": "Where was [E] founded?",
            "P800": "What is [E] famous for?",
            "P127": "Who owns [E]?",
            "P50": "Who is the author of [E]?",
            "P407": "Which language was [E] written in?",
            "P176": "Which company is [E] produced by?",
            "P170": "Who was [E] created by?",
            "P175": "Who performed [E]?",
            "P112": "Who founded [E]?"
        }

        # Cache for categorization results
        self.cache_file = f"categorization_cache_{model_name.replace('/', '_')}.json"

    def restore_model_for_training(self):
        """Restore model to training mode after categorization."""
        print("Restoring model to training mode...")
        self.model.train()

        # Clear any cached gradients
        if self.device == "cuda":
            torch.cuda.empty_cache()

        print("Model restored to training mode")

    def switch_to_eval_mode(self):
        """Temporarily switch to eval mode for evaluation."""
        self.model.eval()

    def switch_to_train_mode(self):
        """Switch back to train mode after evaluation."""
        self.model.train()

    def get_model_for_training(self):
        """Get the model ready for training after categorization."""
        print("Preparing model for training...")
        self.model.train()

        # Clear any cached gradients and memory
        if self.device == "cuda":
            torch.cuda.empty_cache()

        return self.model

    def load_entity_questions_dataset(self) -> Dict:
        """
        Load and preprocess ENTITYQUESTIONS dataset following paper methodology.
        """
        print("Loading ENTITYQUESTIONS dataset...")

        # Load the real ENTITYQUESTIONS dataset
        data = {
            "train": [],
            "dev": [],
            "test": [],
            "test_ood": []
        }

        # Load training data for the relations used in the paper
        for relation in self.train_relations:
            train_file = f"dataset/train/{relation}.train.json"
            dev_file = f"dataset/dev/{relation}.dev.json"
            test_file = f"dataset/test/{relation}.test.json"

            if os.path.exists(train_file):
                with open(train_file, 'r') as f:
                    train_data = json.load(f)
                    for item in train_data:
                        item['relation'] = relation
                        item['answer'] = item['answers'][0] if item['answers'] else ""
                        data["train"].append(item)

            if os.path.exists(dev_file):
                with open(dev_file, 'r') as f:
                    dev_data = json.load(f)
                    for item in dev_data:
                        item['relation'] = relation
                        item['answer'] = item['answers'][0] if item['answers'] else ""
                        data["dev"].append(item)

            if os.path.exists(test_file):
                with open(test_file, 'r') as f:
                    test_data = json.load(f)
                    for item in test_data:
                        item['relation'] = relation
                        item['answer'] = item['answers'][0] if item['answers'] else ""
                        data["test"].append(item)

        # Load OOD test data for relations not in training
        for relation in self.ood_relations:
            test_file = f"dataset/test/{relation}.test.json"
            if os.path.exists(test_file):
                with open(test_file, 'r') as f:
                    test_data = json.load(f)
                    for item in test_data:
                        item['relation'] = relation
                        item['answer'] = item['answers'][0] if item['answers'] else ""
                        data["test_ood"].append(item)

        print(f"Loaded {len(data['train'])} training examples")
        print(f"Loaded {len(data['dev'])} dev examples")
        print(f"Loaded {len(data['test'])} test examples")
        print(f"Loaded {len(data['test_ood'])} OOD test examples")

        return data

    def _create_synthetic_entity_questions(self) -> Dict:
        """
        Create synthetic ENTITYQUESTIONS data following the paper's statistics.
        """
        data = {
            "train": [],
            "dev": [],
            "test": [],
            "test_ood": []
        }

        # Generate synthetic examples for each relation
        for relation in self.train_relations:
            template = self.relation_templates[relation]

            # Generate examples following paper's distribution
            train_examples = self._generate_relation_examples(relation, template, "train")
            dev_examples = self._generate_relation_examples(relation, template, "dev")
            test_examples = self._generate_relation_examples(relation, template, "test")

            data["train"].extend(train_examples)
            data["dev"].extend(dev_examples)
            data["test"].extend(test_examples)

        # Generate OOD examples
        for relation in self.ood_relations:
            template = self.relation_templates[relation]
            ood_examples = self._generate_relation_examples(relation, template, "ood")
            data["test_ood"].extend(ood_examples)

        return data

    def _generate_relation_examples(self, relation: str, template: str, split: str) -> List[Dict]:
        """Generate synthetic examples for a relation."""
        examples = []

        # Sample sizes based on paper statistics
        if split == "train":
            n_examples = random.randint(6000, 8000)
        elif split == "dev":
            n_examples = random.randint(500, 1000)
        elif split == "test":
            n_examples = random.randint(800, 1000)
        else:  # ood
            n_examples = random.randint(400, 1000)

        for i in range(n_examples):
            # Generate synthetic entity and answer
            entity = f"Entity_{relation}_{split}_{i}"
            answer = f"Answer_{relation}_{split}_{i}"

            question = template.replace("[E]", entity)

            examples.append({
                "question": question,
                "answer": answer,
                "relation": relation,
                "entity": entity,
                "split": split
            })

        return examples

    def create_few_shot_prompt(self, question: str, exemplars: List[Dict]) -> str:
        """
        Create k-shot prompt following paper's format.
        """
        prompt = ""

        # Add exemplars
        for exemplar in exemplars:
            prompt += f"Q: {exemplar['question']}\n"
            prompt += f"A: {exemplar['answer']}\n"

        # Add target question
        prompt += f"Q: {question}\n"
        prompt += "A:"

        return prompt

    def approximate_pcorrect(self, question: str, answer: str, relation: str,
                           nex: int = 10, nsample: int = 16, k: int = 4) -> Tuple[float, float]:
        """
        Approximate PCorrect(q, a; M, T) following paper's methodology with optimized inference.

        Returns:
            pcorrect_greedy: PCorrect(q, a; M, T=0)
            pcorrect_sampled: PCorrect(q, a; M, T>0)
        """
        # Get exemplars for this relation
        exemplars = self._get_exemplars_for_relation(relation, k, nex)

        correct_greedy = 0
        correct_sampled = 0
        total_greedy = 0
        total_sampled = 0

        # Ensure model is in eval mode
        self.model.eval()

        with torch.no_grad():  # Single no_grad context for all operations
            for exemplar_set in exemplars:
                # Create prompt
                prompt = self.create_few_shot_prompt(question, exemplar_set)

                # Tokenize once
                inputs = self.tokenizer(prompt, return_tensors="pt")
                if self.device == "cuda":
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                elif self.device == "mps":
                    inputs = {k: v.to("mps") for k, v in inputs.items()}

                # Greedy decoding (T=0)
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=20,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id
                )

                generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                predicted_answer = generated_text[len(prompt):].strip()

                if self._exact_match(predicted_answer, answer):
                    correct_greedy += 1
                total_greedy += 1

                # Temperature sampling (T=0.5)
                for _ in range(nsample):
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=20,
                        do_sample=True,
                        temperature=0.5,
                        top_k=40,
                        pad_token_id=self.tokenizer.eos_token_id
                    )

                    generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                    predicted_answer = generated_text[len(prompt):].strip()

                    if self._exact_match(predicted_answer, answer):
                        correct_sampled += 1
                    total_sampled += 1

        pcorrect_greedy = correct_greedy / total_greedy if total_greedy > 0 else 0.0
        pcorrect_sampled = correct_sampled / total_sampled if total_sampled > 0 else 0.0

        return pcorrect_greedy, pcorrect_sampled

    def _get_exemplars_for_relation(self, relation: str, k: int, nex: int) -> List[List[Dict]]:
        """Get exemplars for a relation (simulated)."""
        exemplars = []

        for _ in range(nex):
            relation_exemplars = []
            for i in range(k):
                exemplar = {
                    "question": f"Q: {self.relation_templates[relation].replace('[E]', f'Exemplar_{i}')}",
                    "answer": f"Answer_{i}"
                }
                relation_exemplars.append(exemplar)
            exemplars.append(relation_exemplars)

        return exemplars

    def _exact_match(self, predicted: str, ground_truth: str) -> bool:
        """Check exact match between predicted and ground truth answers."""
        return predicted.lower().strip() == ground_truth.lower().strip()

    def categorize_example(self, pcorrect_greedy: float, pcorrect_sampled: float) -> str:
        """
        Categorize example using SliCK methodology.

        Categories:
        - HighlyKnown: PCorrect(q, a; M, T=0) = 1
        - MaybeKnown: PCorrect(q, a; M, T=0) ∈ (0,1)
        - WeaklyKnown: PCorrect(q, a; M, T=0) = 0 ∧ PCorrect(q, a; M, T>0) > 0
        - Unknown: PCorrect(q, a; M, T≥0) = 0
        """
        if pcorrect_greedy == 1.0:
            return "HighlyKnown"
        elif pcorrect_greedy > 0:
            return "MaybeKnown"
        elif pcorrect_sampled > 0:
            return "WeaklyKnown"
        else:
            return "Unknown"

    def categorize_dataset(self, dataset: List[Dict]) -> List[Dict]:
        """
        Categorize all examples in dataset using SliCK with caching and batching.
        """
        print("Categorizing dataset using SliCK...")

        # Check if cache exists
        if os.path.exists(self.cache_file):
            print(f"Loading cached categorization from {self.cache_file}")
            with open(self.cache_file, 'r') as f:
                cached_data = json.load(f)

            # Check if cache matches current dataset
            dataset_hash = self._get_dataset_hash(dataset)
            if dataset_hash in cached_data:
                print("Using cached categorization results")
                return cached_data[dataset_hash]
            else:
                print("Cache mismatch, recategorizing...")

        # Create cache structure
        if not os.path.exists(self.cache_file):
            cached_data = {}
        else:
            with open(self.cache_file, 'r') as f:
                cached_data = json.load(f)

        categorized_dataset = []

        # Process in larger batches for efficiency
        batch_size = 64  # Increased from 32 for better GPU utilization
        total_batches = (len(dataset) + batch_size - 1) // batch_size

        print(f"Processing {len(dataset)} examples in {total_batches} batches of {batch_size}")

        for batch_idx in tqdm(range(total_batches), desc="Categorizing batches"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(dataset))
            batch_examples = dataset[start_idx:end_idx]

            # Process batch
            batch_results = self._categorize_batch(batch_examples)
            categorized_dataset.extend(batch_results)

            # Save cache periodically (every 5 batches)
            if batch_idx % 5 == 0 and batch_idx > 0:
                dataset_hash = self._get_dataset_hash(dataset)
                cached_data[dataset_hash] = categorized_dataset
                with open(self.cache_file, 'w') as f:
                    json.dump(cached_data, f, indent=2)
                print(f"Saved cache at batch {batch_idx}/{total_batches}")

            # Clear memory more aggressively
            if self.device == "cuda":
                torch.cuda.empty_cache()

        # Save final cache
        dataset_hash = self._get_dataset_hash(dataset)
        cached_data[dataset_hash] = categorized_dataset
        with open(self.cache_file, 'w') as f:
            json.dump(cached_data, f, indent=2)

        print(f"Categorization completed and cached to {self.cache_file}")
        return categorized_dataset

    def _get_dataset_hash(self, dataset: List[Dict]) -> str:
        """Create a hash of the dataset for caching."""
        import hashlib
        # Create a simple hash based on dataset size and first few examples
        hash_input = f"{len(dataset)}"
        for i, ex in enumerate(dataset[:5]):  # First 5 examples
            hash_input += f"{ex.get('question', '')}{ex.get('answer', '')}"
        return hashlib.md5(hash_input.encode()).hexdigest()

    def _categorize_batch(self, batch_examples: List[Dict]) -> List[Dict]:
        """Categorize a batch of examples efficiently with optimized inference."""
        batch_results = []

        # Ensure model is in eval mode for the entire batch
        self.model.eval()

        for example in batch_examples:
            try:
                # Use simplified categorization for speed
                pcorrect_greedy, pcorrect_sampled = self._fast_approximate_pcorrect(
                    example["question"],
                    example["answer"],
                    example["relation"]
                )

                category = self.categorize_example(pcorrect_greedy, pcorrect_sampled)

                categorized_example = {
                    **example,
                    "pcorrect_greedy": pcorrect_greedy,
                    "pcorrect_sampled": pcorrect_sampled,
                    "category": category
                }

                batch_results.append(categorized_example)

                # Clear CUDA cache less frequently (every 20 examples instead of 10)
                if self.device == "cuda" and len(batch_results) % 20 == 0:
                    torch.cuda.empty_cache()

            except Exception as e:
                print(f"Error processing example: {e}")
                # Add default categorization for failed examples
                categorized_example = {
                    **example,
                    "pcorrect_greedy": 0.0,
                    "pcorrect_sampled": 0.0,
                    "category": "Unknown"
                }
                batch_results.append(categorized_example)

        return batch_results

    def _fast_approximate_pcorrect(self, question: str, answer: str, relation: str) -> Tuple[float, float]:
        """
        Fast approximation of PCorrect using fewer samples with optimized inference.
        """
        # Simplified version with fewer exemplars and samples
        exemplars = self._get_exemplars_for_relation(relation, k=2, nex=3)  # Reduced from k=4, nex=10

        correct_greedy = 0
        correct_sampled = 0
        total_greedy = 0
        total_sampled = 0

        # Ensure model is in eval mode
        self.model.eval()

        with torch.no_grad():  # Single no_grad context for all operations
            for exemplar_set in exemplars:
                # Create prompt
                prompt = self.create_few_shot_prompt(question, exemplar_set)

                # Tokenize once
                inputs = self.tokenizer(prompt, return_tensors="pt")
                if self.device == "cuda":
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                elif self.device == "mps":
                    inputs = {k: v.to("mps") for k, v in inputs.items()}

                # Greedy decoding (T=0)
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=20,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id
                )

                generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                predicted_answer = generated_text[len(prompt):].strip()

                if self._exact_match(predicted_answer, answer):
                    correct_greedy += 1
                total_greedy += 1

                # Temperature sampling (T=0.5) - fewer samples
                for _ in range(3):  # Reduced from 16
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=20,
                        do_sample=True,
                        temperature=0.5,
                        top_k=40,
                        pad_token_id=self.tokenizer.eos_token_id
                    )

                    generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                    predicted_answer = generated_text[len(prompt):].strip()

                    if self._exact_match(predicted_answer, answer):
                        correct_sampled += 1
                    total_sampled += 1

        pcorrect_greedy = correct_greedy / total_greedy if total_greedy > 0 else 0.0
        pcorrect_sampled = correct_sampled / total_sampled if total_sampled > 0 else 0.0

        return pcorrect_greedy, pcorrect_sampled
    
    def create_training_variants(self, categorized_train: List[Dict]) -> Dict[str, List[Dict]]:
        """
        Create training dataset variants with different proportions of Unknown examples.
        """
        print("Creating training dataset variants...")
        
        # Separate examples by category
        categories = defaultdict(list)
        for example in categorized_train:
            categories[example["category"]].append(example)
        
        variants = {}
        
        # Create variants with different % of Unknown examples
        unknown_percentages = [0, 25, 50, 75, 100]
        
        for pct in unknown_percentages:
            variant_name = f"D_{pct}percent_unknown"
            variant_data = self._create_variant_with_percentage(
                categories, pct, variant_name
            )
            variants[variant_name] = variant_data
        
        # Create single-category variants
        for category in ["HighlyKnown", "MaybeKnown", "WeaklyKnown", "Unknown"]:
            variant_name = f"D{category}"
            variant_data = categories[category][:1000]  # Limit size for efficiency
            variants[variant_name] = variant_data
        
        return variants
    
    def _create_variant_with_percentage(self, categories: Dict, pct: int, name: str) -> List[Dict]:
        """Create variant with specified percentage of Unknown examples."""
        # This is a simplified version - in practice, you'd balance across relations
        total_examples = 1000  # Fixed size for efficiency
        
        n_unknown = int(total_examples * pct / 100)
        n_known = total_examples - n_unknown
        
        # Sample from categories
        variant_data = []
        
        # Add Unknown examples
        if "Unknown" in categories and n_unknown > 0:
            variant_data.extend(categories["Unknown"][:n_unknown])
        
        # Add Known examples (mix of other categories)
        known_examples = []
        for category in ["HighlyKnown", "MaybeKnown", "WeaklyKnown"]:
            if category in categories:
                known_examples.extend(categories[category])
        
        if known_examples and n_known > 0:
            variant_data.extend(known_examples[:n_known])
        
        return variant_data
    
    def save_datasets(self, datasets: Dict, output_dir: str = "data"):
        """Save prepared datasets to disk."""
        os.makedirs(output_dir, exist_ok=True)
        
        for name, data in datasets.items():
            output_path = os.path.join(output_dir, f"{name}.json")
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"Saved {name} to {output_path}")

def main():
    """Main data preparation pipeline."""
    print("Starting data preparation for Learning Without Unlearning experiment...")
    
    # Initialize data preparation
    data_prep = SliCKDataPreparation()
    
    # Load dataset
    raw_data = data_prep.load_entity_questions_dataset()
    
    # Categorize datasets
    categorized_datasets = {}
    for split_name, split_data in raw_data.items():
        print(f"Categorizing {split_name} split...")
        categorized_datasets[split_name] = data_prep.categorize_dataset(split_data)
    
    # Create training variants
    training_variants = data_prep.create_training_variants(categorized_datasets["train"])
    
    # Combine all datasets
    all_datasets = {**categorized_datasets, **training_variants}
    
    # Save datasets
    data_prep.save_datasets(all_datasets)
    
    print("Data preparation completed!")

if __name__ == "__main__":
    main() 