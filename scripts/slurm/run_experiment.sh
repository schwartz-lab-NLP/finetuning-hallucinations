#!/bin/bash
# Single-GPU fine-tuning run. Edit the flags at the bottom, then:
#
#     sbatch scripts/slurm/run_experiment.sh
#
# The exact configurations behind the paper's runs are in
# docs/paper-configurations.md — copy one in place of the block below.
#
# The --gres line uses this cluster's generic-resource naming (gg:g4 = GPUs with
# >=40GB). Replace it with whatever your scheduler expects, e.g. --gres=gpu:a40:1.

#SBATCH --job-name=hallucination-experiment
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=60g
#SBATCH --ntasks-per-node=1
#SBATCH --time=24:00:00
#SBATCH -c1
#SBATCH --output=output/experiment_%j.log
#SBATCH --error=output/experiment_%j.err

set -euo pipefail

source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"

module load cuda nvidia
source "$VENV/bin/activate"

# `module load cuda` sets CUDA_HOME for this shell, but child processes started
# by srun/torchrun do not reliably inherit it — derive and re-export explicitly.
if [ -z "${CUDA_HOME:-}" ]; then
    _nvcc=$(command -v nvcc || true)
    [ -n "$_nvcc" ] && export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$_nvcc")")")"
fi
echo "CUDA_HOME=${CUDA_HOME:-unset}"
nvidia-smi

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

# Credentials come from your environment, never from this file:
#   export WANDB_API_KEY=...      # for --use_wandb
#   export TOGETHER_API_KEY=...   # for --run_alpaca_eval

RUN_NAME="${RUN_NAME:-baseline}"

set -x
python "$REPO_ROOT/scripts/run_experiment.py" \
    --model_name Qwen/Qwen2.5-1.5B \
    --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
    --allowed_relations P17,P36,P407,P495 \
    --known_ratio 0.5 \
    --training_size 8000 \
    --eval_size all \
    --epochs 100 \
    --batch_size 128 \
    --learning_rate 5e-5 \
    --no_lora \
    --expand_without_freezing \
    --filter_unknown_from_validation \
    --plot_results \
    --output_dir "$RESULTS_DIR/$RUN_NAME"
set +x
