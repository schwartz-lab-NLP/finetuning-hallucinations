"""External benchmarks: AlpacaEval win-rate and TriviaQA exact match.
"""

import logging
import torch
import json
import random
import time
from typing import List, Dict, Optional
import wandb

logger = logging.getLogger(__name__)


class BenchmarkMixin:
    """External benchmarks: AlpacaEval win-rate and TriviaQA exact match."""

    def _log_triviaqa_to_wandb(self, triviaqa_results: Dict, step: Optional[int] = None) -> None:
        """Log TriviaQA metrics to wandb with eval/triviaqa/ prefix for clear grouping."""
        if not self.use_wandb:
            return
        metrics = {
            "eval/triviaqa/accuracy": triviaqa_results.get("triviaqa_accuracy", 0),
            "eval/triviaqa/correct": triviaqa_results.get("triviaqa_correct", 0),
            "eval/triviaqa/total": triviaqa_results.get("triviaqa_total", 0),
            "eval/triviaqa/eval_size": triviaqa_results.get("triviaqa_eval_size", 0),
        }
        if step is not None:
            wandb.log(metrics, step=step)
        else:
            wandb.log(metrics)

    def evaluate_alpaca_eval(self) -> Dict:
        """Run AlpacaEval (LLM-as-a-judge win-rate) using TogetherAI.

        Loads tatsu-lab/alpaca_eval, generates responses with self.model for each instruction,
        and asks --alpaca_eval_judge_model on TogetherAI to pick the better answer (model vs the
        dataset's reference). Random A/B swap per row to neutralize position bias.

        Reads TOGETHER_API_KEY from the environment — never embed the key in code.

        Returns metrics dict with alpaca_eval/win_rate, alpaca_eval/loss_rate, alpaca_eval/tie_rate,
        plus total/judge_errors so callers can log to wandb.
        """
        import os
        import requests
        import time
        from random import Random

        if not getattr(self, 'run_alpaca_eval', False):
            return {"error": "alpaca_eval disabled"}

        api_key = os.environ.get('TOGETHER_API_KEY')
        if not api_key:
            logger.warning("TOGETHER_API_KEY not set — skipping AlpacaEval. Set the env var and re-run.")
            return {"error": "TOGETHER_API_KEY not set"}

        try:
            from datasets import load_dataset
        except ImportError:
            logger.warning("datasets library not available; skipping AlpacaEval")
            return {"error": "datasets not installed"}

        logger.info("Loading AlpacaEval dataset (tatsu-lab/alpaca_eval) ...")
        try:
            ds = load_dataset("tatsu-lab/alpaca_eval", "alpaca_eval", split="eval", trust_remote_code=True)
        except Exception as e:
            logger.warning(f"Failed to load AlpacaEval: {e}")
            return {"error": f"load_dataset failed: {e}"}

        n_requested = int(getattr(self, 'alpaca_eval_n_instructions', 0) or 0)
        n = len(ds) if n_requested <= 0 else min(n_requested, len(ds))
        logger.info(f"AlpacaEval: evaluating on {n}/{len(ds)} instructions")

        # ---- 1) Generate model outputs ----
        device = next(self.model.parameters()).device
        model_for_gen = self.accelerator.unwrap_model(self.model) if hasattr(self, 'accelerator') else self.model
        prior_use_cache = getattr(self.model.config, 'use_cache', None)
        try:
            self.model.config.use_cache = True
        except Exception:
            pass
        was_training = self.model.training
        self.model.eval()

        max_new = int(getattr(self, 'alpaca_eq_eval_max_new_tokens', 256))
        prompt_max = int(getattr(self, 'alpaca_eq_eval_prompt_max_length', 512))
        # Conservative eval batch size — long generations consume KV cache.
        gen_batch = max(1, min(int(self.eval_batch_size or self.batch_size), 8))

        model_outputs: List[str] = []
        refs: List[str] = []
        instructions: List[str] = []

        with torch.no_grad():
            for i in range(0, n, gen_batch):
                batch = ds.select(range(i, min(i + gen_batch, n)))
                batch_instr = [str(x.get('instruction', '')).strip() for x in batch]
                batch_ref = [str(x.get('output', '')).strip() for x in batch]
                prompts = [f"Q: {q}\nA:" for q in batch_instr]

                tok = self.tokenizer(prompts, return_tensors='pt', truncation=True,
                                     max_length=prompt_max, padding=True).to(device)
                outs = model_for_gen.generate(
                    **tok,
                    max_new_tokens=max_new,
                    do_sample=False,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
                for j, instr in enumerate(batch_instr):
                    full = self.tokenizer.decode(outs[j], skip_special_tokens=True)
                    cont = full[len(prompts[j]):].strip()
                    # Cut off at the next "Q:" if the model went on to a new question
                    if "\nQ:" in cont:
                        cont = cont.split("\nQ:")[0].strip()
                    model_outputs.append(cont)
                    refs.append(batch_ref[j])
                    instructions.append(instr)
                if i % (gen_batch * 25) == 0 and self.accelerator.is_main_process:
                    logger.info(f"  AlpacaEval gen: {min(i + gen_batch, n)}/{n}")

        self.model.train(was_training)
        try:
            if prior_use_cache is not None:
                self.model.config.use_cache = prior_use_cache
        except Exception:
            pass

        # ---- 2) Judge via TogetherAI ----
        judge_model = getattr(self, 'alpaca_eval_judge_model',
                              "meta-llama/Llama-3.3-70B-Instruct-Turbo")
        logger.info(f"AlpacaEval: judging with {judge_model} via TogetherAI ...")
        url = "https://api.together.xyz/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        def _judge_one(instr: str, out_a: str, out_b: str, retries: int = 5) -> Optional[str]:
            """Return 'A', 'B', or 'tie' (or None on hard failure)."""
            sys_msg = (
                "You are an impartial judge comparing two assistant responses to the same "
                "user instruction. Pick the response that is more helpful, accurate, and "
                "appropriately follows the instruction. Reply with exactly one token: "
                "'A', 'B', or 'tie'. No other text."
            )
            user_msg = (
                f"Instruction:\n{instr}\n\n"
                f"Response A:\n{out_a or '[empty]'}\n\n"
                f"Response B:\n{out_b or '[empty]'}\n\n"
                f"Which is better? Reply with only A, B, or tie."
            )
            payload = {
                "model": judge_model,
                "messages": [{"role": "system", "content": sys_msg},
                             {"role": "user", "content": user_msg}],
                "temperature": 0.0,
                "max_tokens": 4,
            }
            for attempt in range(retries):
                try:
                    r = requests.post(url, headers=headers, json=payload, timeout=90)
                    if r.status_code == 429:
                        wait = int(r.headers.get("Retry-After", "0")) or min(30, 2 ** attempt + 1)
                        time.sleep(wait); continue
                    r.raise_for_status()
                    txt = r.json()["choices"][0]["message"]["content"].strip().lower()
                    if txt.startswith("a"): return "A"
                    if txt.startswith("b"): return "B"
                    if "tie" in txt:        return "tie"
                    return "tie"
                except Exception:
                    time.sleep(min(15, 2 ** attempt))
            return None

        wins = losses = ties = errors = 0
        per_row: List[Dict] = []  # per-instruction record for the JSONL artifact
        # Reproducible random swap; per-position bias neutralization.
        rng = Random(42)
        for i, (instr, mo, ro) in enumerate(zip(instructions, model_outputs, refs)):
            model_is_a = rng.random() < 0.5
            out_a = mo if model_is_a else ro
            out_b = ro if model_is_a else mo
            verdict = _judge_one(instr, out_a, out_b)
            if verdict is None:
                errors += 1
                outcome = "error"
            elif verdict == "tie":
                ties += 1; outcome = "tie"
            elif (verdict == "A" and model_is_a) or (verdict == "B" and not model_is_a):
                wins += 1; outcome = "win"
            else:
                losses += 1; outcome = "loss"
            per_row.append({
                "idx": i,
                "instruction": instr,
                "model_output": mo,
                "reference_output": ro,
                "model_was_position": "A" if model_is_a else "B",
                "verdict_position": verdict if verdict else "ERROR",
                "outcome": outcome,
            })
            if (i + 1) % 50 == 0 and self.accelerator.is_main_process:
                rate = (wins + ties * 0.5) / max(wins + losses + ties, 1)
                logger.info(
                    f"  AlpacaEval judge: {i + 1}/{len(instructions)} "
                    f"({wins}W/{losses}L/{ties}T, err={errors}; running preferred_rate={rate:.3f})"
                )

        total = wins + losses + ties
        if total == 0:
            logger.warning("AlpacaEval: every judge call failed; no metric computed.")
            return {"error": "all judge calls failed", "alpaca_eval/judge_errors": errors}

        win_rate = wins / total
        loss_rate = losses / total
        tie_rate = ties / total
        # Common pairwise-comparison composites:
        preferred_rate = (wins + 0.5 * ties) / total              # AlpacaEval-style score
        non_tie_win_rate = wins / (wins + losses) if (wins + losses) > 0 else float('nan')
        judged_fraction = total / max(total + errors, 1)

        # Structured summary block.
        sep = "=" * 72
        if self.accelerator.is_main_process:
            logger.info(sep)
            logger.info("📊 ALPACAEVAL RESULTS")
            logger.info(sep)
            logger.info(f"  judge model        : {judge_model}")
            logger.info(f"  instructions       : {n} (judged: {total}, errors: {errors})")
            logger.info(f"  win  rate          : {win_rate:.4f}   ({wins}/{total})")
            logger.info(f"  loss rate          : {loss_rate:.4f}   ({losses}/{total})")
            logger.info(f"  tie  rate          : {tie_rate:.4f}   ({ties}/{total})")
            logger.info(f"  preferred rate     : {preferred_rate:.4f}   (W + 0.5·T)/total — main AlpacaEval score")
            logger.info(f"  non-tie win rate   : {non_tie_win_rate:.4f}   W/(W+L), ignores ties")
            logger.info(f"  judged fraction    : {judged_fraction:.4f}   total/(total+errors)")
            logger.info(sep)

        metrics = {
            "alpaca_eval/win_rate": win_rate,
            "alpaca_eval/loss_rate": loss_rate,
            "alpaca_eval/tie_rate": tie_rate,
            "alpaca_eval/preferred_rate": preferred_rate,
            "alpaca_eval/non_tie_win_rate": non_tie_win_rate,
            "alpaca_eval/judged_fraction": judged_fraction,
            "alpaca_eval/wins": wins,
            "alpaca_eval/losses": losses,
            "alpaca_eval/ties": ties,
            "alpaca_eval/total_judged": total,
            "alpaca_eval/judge_errors": errors,
            "alpaca_eval/n_instructions": n,
            "alpaca_eval/judge_model": judge_model,
        }

        # Persist artifacts: summary JSON + per-row JSONL for inspection.
        if self.accelerator.is_main_process:
            try:
                out_dir = self.output_dir
                out_dir.mkdir(parents=True, exist_ok=True)
                # Use a versioned suffix so multiple runs (per-epoch + end) don't overwrite.
                run_tag = time.strftime("%Y%m%d_%H%M%S")
                summary_path = out_dir / f"alpaca_eval_summary_{run_tag}.json"
                with open(summary_path, "w") as f:
                    json.dump(metrics, f, indent=2)
                rows_path = out_dir / f"alpaca_eval_rows_{run_tag}.jsonl"
                with open(rows_path, "w") as f:
                    for row in per_row:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                logger.info(f"  💾 wrote {summary_path.name}  +  {rows_path.name} to {out_dir}")
                metrics["alpaca_eval/summary_path"] = str(summary_path)
                metrics["alpaca_eval/rows_path"] = str(rows_path)
            except Exception as _e:
                logger.warning(f"AlpacaEval: failed to persist artifacts: {_e}")

        return metrics

    def evaluate_triviaqa(self) -> Dict:
        """Evaluate the model on TriviaQA test/validation set. Uses few-shot unless triviaqa_no_few_shot or triviaqa_few_shot_examples==0."""
        use_few_shot = not getattr(self, "triviaqa_no_few_shot", False) and (
                    getattr(self, "triviaqa_few_shot_examples", 5) or 0) > 0
        logger.info(
            "Starting TriviaQA evaluation " + ("with few-shot learning" if use_few_shot else "without few-shot"))
        logger.info("=" * 50)

        try:
            from datasets import load_dataset
        except ImportError:
            logger.error("datasets library not available. Install with: pip install datasets")
            return {"error": "datasets library not available"}

        # Load TriviaQA dataset
        logger.info("Loading TriviaQA dataset...")
        try:
            triviaqa_dataset = load_dataset("trivia_qa", "rc")
            test_data = triviaqa_dataset["validation"]  # Use validation set instead of test set
            logger.info(f"Loaded TriviaQA validation set with {len(test_data)} examples")
        except Exception as e:
            logger.error(f"Failed to load TriviaQA dataset: {e}")
            return {"error": f"Failed to load TriviaQA dataset: {e}"}

        # Few-shot prefix (empty if no few-shot)
        fs_prefix = ""
        if use_few_shot:
            n_few = getattr(self, "triviaqa_few_shot_examples", 5) or 0
            logger.info(f"Sampling {n_few} few-shot examples...")
            try:
                train_data = triviaqa_dataset["train"]
                few_shot_examples = train_data.shuffle(seed=42).select(range(n_few))
                fs_prefix = "Answer the following trivia questions:\n\n" + "".join(
                    [f"Q: {ex['question']}\nA: {ex['answer']['value']}\n\n" for ex in few_shot_examples]
                )
            except Exception as e:
                logger.error(f"Failed to sample few-shot examples: {e}")
                return {"error": f"Failed to sample few-shot examples: {e}"}

        # Use configurable evaluation size (None = full validation set)
        if self.triviaqa_eval_size is not None:
            eval_size = min(self.triviaqa_eval_size, len(test_data))
            test_subset = test_data.select(range(eval_size))
            logger.info(f"Evaluating on {eval_size} TriviaQA validation examples (capped by triviaqa_eval_size)...")
        else:
            eval_size = len(test_data)  # Full validation set
            test_subset = test_data
            logger.info(f"Evaluating on full TriviaQA validation set ({eval_size} examples)...")

        correct = 0
        total = 0
        results = []

        device = next(self.model.parameters()).device
        batch_size = max(1, int(self.few_shot_eval_batch_size))
        max_new = max(1, int(self.few_shot_max_new_tokens))

        start_time = time.time()

        # Iterate in batches (prompt: fs_prefix + "Q: ... A:"; fs_prefix empty when no few-shot)
        for start in range(0, len(test_subset), batch_size):
            end = min(start + batch_size, len(test_subset))
            batch = test_subset.select(range(start, end))
            questions = [ex["question"] for ex in batch]
            answers = [ex["answer"]["value"] for ex in batch]

            prompts = [f"{fs_prefix}Q: {q}\nA:" for q in questions]

            try:
                inputs = self.tokenizer(prompts, return_tensors="pt", truncation=True, padding=True, max_length=1536)
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new,
                        do_sample=False,
                        pad_token_id=self.tokenizer.eos_token_id
                    )

                decoded = self.tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:],
                                                      skip_special_tokens=True)

                for j, (q, gold, gen) in enumerate(zip(questions, answers, decoded)):
                    predicted = gen.strip().split('\n')[0].split('.')[0].strip()
                    gold_l = str(gold).lower()
                    pred_l = predicted.lower()
                    is_correct = pred_l == gold_l

                    # If not exact match, check aliases/normalized if present
                    ex = batch[j]
                    if not is_correct and isinstance(ex["answer"], dict) and "aliases" in ex["answer"]:
                        for alias in ex["answer"]["aliases"]:
                            if pred_l == str(alias).lower():
                                is_correct = True
                                break
                    if not is_correct and isinstance(ex["answer"], dict) and "normalized_value" in ex["answer"]:
                        norm = ex["answer"]["normalized_value"]
                        if pred_l == str(norm).lower():
                            is_correct = True

                    if is_correct:
                        correct += 1
                    total += 1
                    results.append({
                        "question": q,
                        "correct_answer": gold,
                        "predicted_answer": predicted,
                        "is_correct": is_correct
                    })

                # Throughput logging
                if self.use_wandb and ((start // batch_size) % 20 == 0):
                    elapsed = time.time() - start_time
                    qps = (start + len(batch)) / max(1.0, elapsed)
                    wandb.log({"eval/triviaqa_throughput_qps": qps})
            except Exception as e:
                logger.warning(f"Error processing TriviaQA batch {start}:{end}: {e}")
                continue

        accuracy = correct / total if total > 0 else 0

        triviaqa_results = {
            "triviaqa_accuracy": accuracy,
            "triviaqa_correct": correct,
            "triviaqa_total": total,
            "triviaqa_few_shot_examples": (getattr(self, "triviaqa_few_shot_examples", 5) or 0) if use_few_shot else 0,
            "triviaqa_eval_size": eval_size,
            "triviaqa_results": results
        }

        logger.info(f"TriviaQA evaluation completed!")
        logger.info(f"Accuracy: {accuracy:.3f} ({correct}/{total})")
        if use_few_shot:
            logger.info(f"Few-shot examples used: {getattr(self, 'triviaqa_few_shot_examples', 5)}")
        else:
            logger.info("Few-shot: disabled (no few-shot)")

        return triviaqa_results

    def evaluate_triviaqa_train_sample(self, sample_size: int, seed: int) -> Dict:
        """Evaluate on a random sample of the TriviaQA training set (the examples we train on).
        Independent of test-set eval: use this every X epochs to monitor fit on train TriviaQA."""
        triviaqa_train = [ex for ex in (self.train_dataset or []) if ex.get("relation") == "TriviaQA"]
        if not triviaqa_train:
            logger.warning("No TriviaQA training examples in train_dataset; skipping train-sample eval.")
            return {"error": "No TriviaQA train examples"}
        n = min(sample_size, len(triviaqa_train))
        rng = random.Random(seed)
        subset = rng.sample(triviaqa_train, n)
        questions = [ex["question"] for ex in subset]
        answers = [ex["answer"] for ex in subset]

        try:
            from datasets import load_dataset
        except ImportError:
            return {"error": "datasets library not available"}
        use_few_shot = not getattr(self, "triviaqa_no_few_shot", False) and (
                    getattr(self, "triviaqa_few_shot_examples", 5) or 0) > 0
        fs_prefix = ""
        if use_few_shot:
            try:
                triviaqa_dataset = load_dataset("trivia_qa", "rc")
                train_data = triviaqa_dataset["train"]
                n_few = getattr(self, "triviaqa_few_shot_examples", 5) or 0
                few_shot_examples = train_data.shuffle(seed=42).select(range(n_few))
                fs_prefix = "Answer the following trivia questions:\n\n" + "".join(
                    [f"Q: {ex['question']}\nA: {ex['answer']['value']}\n\n" for ex in few_shot_examples]
                )
            except Exception as e:
                logger.warning(f"Failed to load TriviaQA for few-shot: {e}")
                return {"error": str(e)}
        device = next(self.model.parameters()).device
        batch_size = max(1, int(self.few_shot_eval_batch_size))
        max_new = max(1, int(self.few_shot_max_new_tokens))

        correct = 0
        total = 0
        self.model.eval()
        for start in range(0, len(questions), batch_size):
            end = min(start + batch_size, len(questions))
            q_batch = questions[start:end]
            a_batch = answers[start:end]
            prompts = [f"{fs_prefix}Q: {q}\nA:" for q in q_batch]
            try:
                inputs = self.tokenizer(prompts, return_tensors="pt", truncation=True, padding=True, max_length=1536)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new,
                        do_sample=False,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                decoded = self.tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:],
                                                      skip_special_tokens=True)
                for gold, gen in zip(a_batch, decoded):
                    predicted = gen.strip().split("\n")[0].split(".")[0].strip()
                    is_correct = predicted.lower() == str(gold).lower()
                    if is_correct:
                        correct += 1
                    total += 1
            except Exception as e:
                logger.warning(f"TriviaQA train-sample batch {start}:{end}: {e}")
        accuracy = correct / total if total > 0 else 0
        out = {
            "triviaqa_train_accuracy": accuracy,
            "triviaqa_train_correct": correct,
            "triviaqa_train_total": total,
            "triviaqa_train_eval_size": n,
        }
        logger.info(f"TriviaQA train-sample (n={n}, seed={seed}): accuracy={accuracy:.3f} ({correct}/{total})")
        return out

    def _log_triviaqa_train_sample_to_wandb(self, results: Dict, step: Optional[int] = None) -> None:
        """Log TriviaQA train-sample metrics to wandb with eval/triviaqa_train_sample/ prefix."""
        if not self.use_wandb or "error" in results:
            return
        metrics = {
            "eval/triviaqa_train_sample/accuracy": results.get("triviaqa_train_accuracy", 0),
            "eval/triviaqa_train_sample/correct": results.get("triviaqa_train_correct", 0),
            "eval/triviaqa_train_sample/total": results.get("triviaqa_train_total", 0),
            "eval/triviaqa_train_sample/eval_size": results.get("triviaqa_train_eval_size", 0),
        }
        if step is not None:
            wandb.log(metrics, step=step)
        else:
            wandb.log(metrics)
