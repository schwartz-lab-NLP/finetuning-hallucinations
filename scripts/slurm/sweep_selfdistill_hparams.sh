#!/usr/local/bin/bash
#SBATCH --job-name=sd-hparam
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=40g
#SBATCH --time=24:00:00
#SBATCH -c1
#SBATCH --array=0-11
#SBATCH --output=output/sd_hparam_%A_%a.log
#SBATCH --error=output/sd_hparam_%A_%a.err

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"



exec 1>>"$OUTPUT_DIR"/sd_hparam_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log 2>&1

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
SYNTH_DIR="${BASE}/dataset_categorized/synthetic_4x500k"


# --- Hyper-parameter sweep ---
# Independent ablations: vary one param, fix the other two at reference values.
# Reference: snapshot_epoch=2, lambda=0.2, temperature=2
#
# Task  | sweep axis        | snapshot_epoch | lambda | temperature
# ------+-------------------+----------------+--------+------------
#   0   | snapshot_epoch=1  |       0        |  1   |     2
#   1   | snapshot_epoch=1  |       1        |  1   |     2
#   2   | snapshot_epoch=2* |       2        |  1   |     2   ← reference
#   3   | snapshot_epoch=3  |       3        |  1   |     2
#   4   | snapshot_epoch=5  |       5        |  1   |     2
#   5   | lambda=1.5        |       2        |  1.5 |     2
#   6   | lambda=0.1        |       2        |  0.1 |     2
#   7   | lambda=0.5        |       2        |  0.5 |     2
#   8   | lambda=1.0        |       2        |  1.0 |     2
#   9   | temperature=0.5   |       2        |  1   |     0.5
#  10   | temperature=1     |       2        |  1   |     1
#  11   | temperature=4     |       2        |  1   |     4
#  12   | temperature=6     |       2        |  1   |    6

SNAPSHOT_EPOCHS=(0 1 2 3 5   2   2   2   2   2   2   2)
LAMBDAS=(1 1 1 1 1   1.5 0.1 0.5 1.0 1   1   1)
TEMPERATURES=(2 2 2 2 2   2   2   2   2   0.5 1   4)

TASK_ID=$SLURM_ARRAY_TASK_ID
SNAP=${SNAPSHOT_EPOCHS[$TASK_ID]}
LAM=${LAMBDAS[$TASK_ID]}
TEMP=${TEMPERATURES[$TASK_ID]}

MODE="sd_snap${SNAP}_lam${LAM}_tmp${TEMP}"
EXTRA_ARGS="--use_self_distill \
  --self_distill_snapshot_epoch $SNAP \
  --self_distill_lambda $LAM \
  --self_distill_temperature $TEMP"

WANDB_GROUP="Qwen2.5-1.5B-self-distill-ablations"
RUN_NAME="epocs-${SNAP}_lambda-${LAM}_temp-${TEMP}"
OUTPUT_DIR="${BASE}/results/sd_hparam_${RUN_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

export WANDB_DIR="${OUTPUT_DIR}/wandb"
mkdir -p "$WANDB_DIR"
export WANDB_MODE=offline

echo "=== CONFIG ==="
echo "Array Task ID: $TASK_ID"
echo "snapshot_epoch: $SNAP  |  lambda: $LAM  |  temperature: $TEMP  (reference: epoch=2, lambda=0.2, temp=1)"
echo "Mode: $MODE"
echo "Synthetic path: $SYNTH_FILE"
echo "Scale: $SCALE"
echo "Wandb group: $WANDB_GROUP"
echo "Run name: $RUN_NAME"
echo "WANDB_DIR (sync later if needed): $WANDB_DIR"
echo "=== END CONFIG ==="

set -x

python3 "$SCRIPT" \
  --model_name "Qwen/Qwen2.5-1.5B" \
  --classified_dataset "$DATA_DIR/categorized/categorized_entityquestions_20sampels.parquet" \
  --output_dir "$OUTPUT_DIR" \
  --known_ratio 0.5 \
  --epochs 50 \
  --plot_results \
  --use_wandb \
  --eval_size all \
  --learning_rate 5e-5 \
  --wandb_project "hallucination-research-1.5b-ablations" \
  --wandb_run_name "$RUN_NAME" \
  --wandb_group "$WANDB_GROUP" \
  --training_size 8000 \
  --no_lora \
  --allowed_relations "P17,P36,P407,P495" \
  --allowed_relations_eval "P17,P36,P407,P495" \
  --wandb_entity guykap12-hebrew-university-of-jerusalem \
  --expand_without_freezing \
  --batch_size 128 \
  --per_step_batch_size 64 \
  --eval_batch_size 512 \
  --eval_size 10000 \
  $EXTRA_ARGS


#torchrun --nproc_per_node=1 --master-addr=127.0.0.1 --master-port=29500 "$REPO_ROOT/scripts/run_experiment.py" \
#    --model_name meta-llama/Llama-3.1-8B \
#    --classified_dataset "$DATA_DIR/categorized"/categorized_entityquestions_20sampels_Llama-3.1-8B.parquet \
#    --output_dir ./results/batch_array_output_test_20250927_215023 \
#    --known_ratio 0.5 \
#    --epochs 100 \
#    --batch_size 32 \
#    --plot_results \
#    --use_wandb \
#    --eval_size all \
#    --learning_rate 1e-5 \
#    --wandb_project hallucination-research-1.5b-ablations \
#    --wandb_run_name Llama-3.1-8B-20k-1e-5-onlyAnswer \
#    --training_size 20000 \
#    --expand_without_freezing \
#    --no_lora \
#    --filter_unknown_from_validation \
#    --wandb_entity guykap12-hebrew-university-of-jerusalem \
#    --allowed_relations P17,P36,P407,P495 \
#    --train_on_answer_only \
#    --wandb_group Llama-3.1-8B
