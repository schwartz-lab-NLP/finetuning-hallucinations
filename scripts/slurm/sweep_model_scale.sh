#!/usr/local/bin/bash
#SBATCH --job-name=topk-selfdist
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=250g
#SBATCH --time=24:00:00
#SBATCH -c1
#SBATCH --array=0
#SBATCH --output=output/topk_selfdist_%A_%a.log
#SBATCH --error=output/topk_selfdist_%A_%a.err

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"



exec 1>>"$OUTPUT_DIR"/topk_selfdist_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log 2>&1

echo "=== SLURM BATCH ARRAY DEBUG INFO ==="
echo "SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_JOB_ID"
echo "SLURM_ARRAY_TASK_ID: $SLURM_ARRAY_TASK_ID"
echo "SLURM_GPUS_PER_NODE: $SLURM_GPUS_PER_NODE"
echo "SLURM_NNODES: $SLURM_NNODES"
echo "SLURM_PROCID: $SLURM_PROCID"
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "Current directory: $(pwd)"
echo "=== END DEBUG INFO ==="

module load cuda
module load nvidia

echo "=== CUDA VERIFICATION ==="
nvidia-smi
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "=== END CUDA VERIFICATION ==="

source "$VENV"/bin/activate

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
# NOTE: export this in your own environment; never commit credentials.
#   export WANDB_API_KEY="..."

# --- Config ---
BASE="$REPO_ROOT"
SCRIPT="${BASE}/scripts/run_experiment.py"
CLASSIFIED="${BASE}/dataset_categorized/categorized_entityquestions_20sampels.parquet"
SYNTH_DIR="${BASE}/dataset_categorized/synthetic_4x500k"

# Single file: tokenmix_tokenmix (tokenmix places + tokenmix countries)
SYNTH_FILE="${SYNTH_DIR}/synthetic_p17_tokenmix_places_tokenmix_countries_5mil.parquet"
SHORT_NAME="tokenmix_tokenmix"

# Fixed scale: 10k
SCALE=10000

# Qwen2.5-1.5B vocab size (for top-k as percentile of vocab)
VOCAB_SIZE=152064

# Percentiles of vocab for top-k: 0.1, 0.2, ..., 1.0 -> 10 array tasks
PERCENTILES=(1.0)
TASK_ID=$SLURM_ARRAY_TASK_ID
PCT=${PERCENTILES[$TASK_ID]}
# k = round(percentile * vocab_size); ensure at least 1
TOPK=$(python3 -c "import math; v=$VOCAB_SIZE; p=$PCT; k=max(1, round(p*v)); print(k)")

BATCH_SIZE=512

CACHE_DIR="$SCRATCH_DIR/topk_cache_${SLURM_JOB_ID}"

# Self-distillation with cached logits and top-k (percentile of vocab)
MODE="selfdistill_topk${PCT}"
EXTRA_ARGS="--use_self_distill --self_distill_snapshot_epoch 4 --self_distill_lambda 0.2 --self_distill_temperature 2 --self_distill_cache_logits --self_distill_cache_topk $PCT"

WANDB_GROUP="p17-tokenmix_tokenmix-10k-topk-selfdistill"
RUN_NAME="${SHORT_NAME}-synth${SCALE}-${MODE}-topk${TOPK}-5e-5"
OUTPUT_DIR="${BASE}/results/p17_topk_selfdist_${RUN_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

echo "=== CONFIG ==="
echo "Array Task ID: $TASK_ID"
echo "Percentile: $PCT -> top-k: $TOPK (of vocab $VOCAB_SIZE)"
echo "Mode: $MODE (batch_size=$BATCH_SIZE)"
echo "Synthetic path: $SYNTH_FILE"
echo "Scale: $SCALE"
echo "Wandb group: $WANDB_GROUP"
echo "Run name: $RUN_NAME"
echo "=== END CONFIG ==="

set -x

python3 "$SCRIPT" \
  --model_name "Qwen/Qwen2.5-1.5B" \
  --classified_dataset "$CLASSIFIED" \
  --output_dir "$OUTPUT_DIR" \
  --known_ratio 1 \
  --epochs 50 \
  --plot_results \
  --use_wandb \
  --eval_size all \
  --learning_rate 5e-5 \
  --wandb_project "hallucination-research-1.5b-ablations" \
  --wandb_run_name "$RUN_NAME" \
  --wandb_group "$WANDB_GROUP" \
  --training_size 4000 \
  --no_lora \
  --allowed_relations "P17,P176" \
  --allowed_relations_eval "P17,P176" \
  --wandb_entity guykap12-hebrew-university-of-jerusalem \
  --synthetic_dataset_path "$SYNTH_FILE" \
  --synthetic_samples_count $SCALE \
  --expand_without_freezing \
  --batch_size 256 \
  --per_step_batch_size 64 \
  --eval_batch_size 512 \
  --eval_per_relation \
  --eval_per_relation_highly_known_only \
  --eval_size 10000 \
  $EXTRA_ARGS
