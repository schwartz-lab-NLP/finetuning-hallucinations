#!/usr/local/bin/bash
#SBATCH --job-name=smoke-test
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=40g
#SBATCH --time=12:00:00
#SBATCH -c1
#SBATCH --array=0-2
#SBATCH --output=output/smoke_test_%A_%a.log
#SBATCH --error=output/smoke_test_%A_%a.err
#SBATCH --killable

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"



exec 1>>"$OUTPUT_DIR"/smoke_test_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log 2>&1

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
export PYTHONUNBUFFERED=1

# --- Config ---
BASE="$REPO_ROOT"
SCRIPT="${BASE}/scripts/run_experiment.py"
CLASSIFIED="${BASE}/dataset_categorized/categorized_entityquestions_20sampels.parquet"

#categorized_entityquestions_Llama3.parquet

TASK_ID=$SLURM_ARRAY_TASK_ID

# ── Task definitions ──────────────────────────────────────────────────────────
# 0: Regular full fine-tuning (paper baseline)
# 1: Self-distillation (snapshot at epoch 2, full vocab)
# 2: Attention output only (o_proj), lr 1e-5
# ─────────────────────────────────────────────────────────────────────────────

if [ "$TASK_ID" -eq 0 ]; then
    MODE="regular"
    EXTRA_ARGS=""
    LR="5e-5"

elif [ "$TASK_ID" -eq 1 ]; then
    MODE="self_distill"
    EXTRA_ARGS="--use_self_distill \
                --self_distill_snapshot_epoch 2 \
                --self_distill_lambda 0.5 \
                --self_distill_temperature 2 \
                --self_distill_cache_topk 1.0"
    LR="5e-5"

elif [ "$TASK_ID" -eq 2 ]; then
    MODE="attn_output_only"
    # Train only the attention output projection (o_proj) — all other params frozen
    EXTRA_ARGS="--trainable_parameter_groups attention_output"
    LR="5e-5"
fi

WANDB_GROUP="smoke-test-main-results"
RUN_NAME="smoke-${MODE}-lr${LR}"
OUTPUT_DIR="${BASE}/results/smoke_test_${MODE}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

export WANDB_DIR="${OUTPUT_DIR}/wandb"
mkdir -p "$WANDB_DIR"
#export WANDB_MODE=offline

echo "=== CONFIG ==="
echo "Array Task ID: $TASK_ID"
echo "Mode: $MODE"
echo "LR: $LR"
echo "Extra args: $EXTRA_ARGS"
echo "Wandb group: $WANDB_GROUP"
echo "Run name: $RUN_NAME"
echo "Output dir: $OUTPUT_DIR"
echo "=== END CONFIG ==="

set -x

python3 "$SCRIPT" \
  --model_name "Qwen/Qwen2.5-1.5B" \
  --classified_dataset "$CLASSIFIED" \
  --output_dir "$OUTPUT_DIR" \
  --known_ratio 0.5 \
  --epochs 100 \
  --plot_results \
  --use_wandb \
  --learning_rate "$LR" \
  --wandb_project "hallucination-research-1.5b-ablations" \
  --wandb_run_name "$RUN_NAME" \
  --wandb_group "$WANDB_GROUP" \
  --wandb_entity guykap12-hebrew-university-of-jerusalem \
  --training_size 8000 \
  --eval_size all \
  --no_lora \
  --allowed_relations P17,P36,P407,P495 \
  --batch_size 128 \
  --per_step_batch_size 32 \
  --train_on_answer_only \
  --eval_batch_size 256 \
  $EXTRA_ARGS

#    --eval_exact_match \
#  --train_on_answer_only \
#  --augment_answers_relational \
#meta-llama/Llama-3.1-8B
#  --grad_amp_factor 5 \

