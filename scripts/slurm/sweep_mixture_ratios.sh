#!/usr/local/bin/bash

#SBATCH --job-name=hallucinations_qwen2_7b_lr_array
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=40g
#SBATCH --time=24:00:00
#SBATCH -c1
#SBATCH --array=0-59
#SBATCH --output=output/lr_array_%A_%a.log
#SBATCH --error=output/lr_array_%A_%a.err
#SBATCH --killable

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"



exec 1>>"$OUTPUT_DIR"/lr_array_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log 2>&1

echo "=== SLURM BATCH ARRAY DEBUG INFO ==="
echo "SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_JOB_ID"
echo "SLURM_ARRAY_TASK_ID: $SLURM_ARRAY_TASK_ID"
echo "SLURM_GPUS_PER_NODE: $SLURM_GPUS_PER_NODE"
echo "SLURM_NNODES: $SLURM_NNODES"
echo "SLURM_PROCID: $SLURM_PROCID"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "Current directory: $(pwd)"
echo "=== END DEBUG INFO ==="

# Load CUDA modules
module load cuda
module load nvidia

# Verify CUDA is available
echo "=== CUDA VERIFICATION ==="
nvidia-smi
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "=== END CUDA VERIFICATION ==="

source "$VENV"/bin/activate

# CUDA optimizations
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Set CUDA device explicitly
export CUDA_VISIBLE_DEVICES=0

# Wandb authentication
# NOTE: export this in your own environment; never commit credentials.
#   export WANDB_API_KEY="..."

# Define learning rates array
LEARNING_RATES=(
    0.000005   # 5e-6
    0.000007   # 7e-6
    0.000009   # 9e-6
    0.00001    # 1e-5
    0.00003    # 3e-5
)
NUM_LR=${#LEARNING_RATES[@]}

# Parameter group ablation configs: display name -> space-separated groups for --trainable_parameter_groups
CONFIG_NAMES=(q k v o qk vo qkvo base_ffn gate_up down_proj embedding attention)
CONFIG_GROUPS=(
    "q_proj"
    "k_proj"
    "v_proj"
    "attention_output"
    "q_proj k_proj"
    "v_proj attention_output"
    "q_proj k_proj v_proj attention_output"
    "base_ffn"
    "gate_proj up_proj"
    "down_proj"
    "embeddings"
    "q_proj k_proj v_proj attention_output"
)
NUM_CONFIGS=${#CONFIG_NAMES[@]}

# Map array task to (config_index, lr_index)
CONFIG_IDX=$((SLURM_ARRAY_TASK_ID / NUM_LR))
LR_IDX=$((SLURM_ARRAY_TASK_ID % NUM_LR))
LR=${LEARNING_RATES[$LR_IDX]}
CONFIG_NAME=${CONFIG_NAMES[$CONFIG_IDX]}
# Expand groups for this config into separate args for python
GROUPS_STR=${CONFIG_GROUPS[$CONFIG_IDX]}
GROUPS_ARGS=($GROUPS_STR)

echo "=== PARAMETER GROUP ABLATION CONFIG ==="
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Config: $CONFIG_NAME (groups: $GROUPS_STR)"
echo "Learning Rate: $LR"
echo "=== END CONFIG ==="

set -x

python3 "$REPO_ROOT/scripts/run_experiment.py" \
  --model_name "Qwen/Qwen2.5-1.5B" \
  --classified_dataset "$DATA_DIR/categorized/categorized_20sampels.parquet" \
  --output_dir "./results/param_group_${CONFIG_NAME}_lr_${LR}_$(date +%Y%m%d_%H%M%S)" \
  --known_ratio 0.5 \
  --epochs 30 \
  --batch_size 128 \
  --plot_results \
  --use_wandb \
  --eval_size all \
  --learning_rate $LR \
  --wandb_project "hallucination-research-1.5b-ablations" \
  --wandb_run_name "Qwen2.5-1.5B-${CONFIG_NAME}-lr-${LR}" \
  --training_size 8000 \
  --trainable_parameter_groups "${GROUPS_ARGS[@]}" \
  --no_lora \
  --wandb_entity guykap12-hebrew-university-of-jerusalem \
  --allowed_relations P17,P36,P407,P495 \
  --wandb_group "param_group_ablations"

