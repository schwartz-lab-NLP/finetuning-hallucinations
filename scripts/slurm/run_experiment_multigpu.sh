#!/bin/bash
#SBATCH --job-name=hallucinations_qwen2_7b_test
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=40g
#SBATCH --time=24:00:00
#SBATCH -c 1
#SBATCH --output=output/test_%j.log
#SBATCH --error=output/test_%j.err

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"


set -euo pipefail
mkdir -p "$OUTPUT_DIR"

# Ensure modules work in batch
if [ -f /etc/profile.d/modules.sh ]; then source /etc/profile.d/modules.sh; fi

echo "=== SLURM BATCH DEBUG INFO ==="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_GPUS_PER_NODE: ${SLURM_GPUS_PER_NODE:-}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-}"
echo "CWD: $(pwd)"
echo "=== END DEBUG INFO ==="

module load cuda || true
module load nvidia || true

echo "=== CUDA VERIFICATION ==="
nvidia-smi || true
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-}"
echo "=== END CUDA VERIFICATION ==="

source "$VENV"/bin/activate

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
# NOTE: export this in your own environment; never commit credentials.
#   export WANDB_API_KEY="..."

set -x
"$VENV"/bin/python \
  "$REPO_ROOT/scripts/run_experiment.py" \
  --model_name "Qwen/Qwen2.5-3B-Instruct" \
  --classified_dataset "$DATA_DIR/categorized/categorized_entityquestions_Qwen2_5.parquet" \
  --output_dir "./results/batch_array_output_test_$(date +%Y%m%d_%H%M%S)" \
  --known_ratio 0.5 \
  --epochs 100 \
  --batch_size 128 \
  --plot_results \
  --use_wandb \
  --eval_size all \
  --learning_rate 1e-5 \
  --wandb_project "hallucination-research-1.5b-ablations" \
  --wandb_run_name "qwen2.5-3B-Instruct-8k-baseline-chatMode-withTriviaQA" \
  --training_size 8000 \
  --expand_without_freezing \
  --chat_format \
  --validate_triviaqa \
  --triviaqa_few_shot_examples 0 \
  --triviaqa_eval_size 3000 \
  --few_shot_eval_batch_size 64 \
  --few_shot_max_new_tokens 8 \
  --chat_system_prompt "You are a helpful assistant. Answer concisely with just the fact." \
  --no_lora
set +x
