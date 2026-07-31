#!/usr/local/bin/bash
#SBATCH --job-name=hallucinations_qwen2_7b_test
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=60g
#SBATCH --time=04:00:00
#SBATCH -c2
#SBATCH --output=output/test_%j.log
#SBATCH --error=output/test_%j.err

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"


set -euo pipefail

exec 1>>"$OUTPUT_DIR"/test_${SLURM_JOB_ID}.log 2>&1

echo "=== SLURM DEBUG INFO ==="
echo "SLURM_ARRAY_JOB_ID: ${SLURM_ARRAY_JOB_ID:-N/A}"
echo "SLURM_ARRAY_TASK_ID: ${SLURM_ARRAY_TASK_ID:-N/A}"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-N/A}"
echo "SLURM_GPUS_PER_NODE: ${SLURM_GPUS_PER_NODE:-N/A}"
echo "SLURM_NNODES: ${SLURM_NNODES:-N/A}"
echo "SLURM_PROCID: ${SLURM_PROCID:-N/A}"
echo "Current directory: $(pwd)"
echo "=== END DEBUG INFO ==="

module load cuda
module load nvidia

echo "=== CUDA VERIFICATION ==="
nvidia-smi || true
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-N/A}"
echo "=== END CUDA VERIFICATION ==="

source "$VENV"/bin/activate

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
# NOTE: export this in your own environment; never commit credentials.
#   export WANDB_API_KEY="..."

set -x

SCRIPT="$REPO_ROOT/scripts/run_experiment.py"
DATASET="$DATA_DIR/categorized/categorized_entityquestions_Qwen_Qwen2-7B_chunked_with_splits.parquet"
MODEL="Qwen/Qwen2-7B"

timestamp() { date +%Y%m%d_%H%M%S; }

run_case() {
  local OUTDIR="$1"
  shift
  python3 "$SCRIPT" \
    --model_name "$MODEL" \
    --classified_dataset "$DATASET" \
    --output_dir "$OUTDIR" \
    --known_ratio 0.5 \
    --epochs 1 \
    --batch_size 128 \
    --learning_rate 1e-5 \
    --training_size 10000 \
    "$@"
}

assert_eq() {
  local got="$1"; shift
  local want="$1"; shift
  local label="$1"
  if [[ "$got" != "$want" ]]; then
    echo "Assertion failed for $label: got $got, want $want" >&2
    exit 1
  fi
}

# Case 1: eval_size=all -> use all selected training examples for eval
OUT1="$RESULTS_DIR/test_case_eval_all_$(timestamp)"
run_case "$OUT1" --eval_size all --use_wandb

META1="$OUT1/dataset_metadata.json"
EVAL1="$OUT1/evaluation_metadata.json"

TRAIN_BEFORE=$(jq -r .selected_train_before_eval_total "$META1")
EVAL_USED_KNOWN=$(jq -r .eval_used_known "$EVAL1")
EVAL_USED_UNKNOWN=$(jq -r .eval_used_unknown "$EVAL1")

assert_eq "$TRAIN_BEFORE" 10000 "selected_train_before_eval_total"
assert_eq "$EVAL_USED_KNOWN" 5000 "eval_used_known (eval_size=all)"
assert_eq "$EVAL_USED_UNKNOWN" 5000 "eval_used_unknown (eval_size=all)"

# Case 2: eval_size=1000 -> use 1000 from each group for eval
OUT2="$RESULTS_DIR/test_case_eval_1000_$(timestamp)"
run_case "$OUT2" --eval_size 1000 --use_wandb

EVAL2="$OUT2/evaluation_metadata.json"
EVAL2_USED_KNOWN=$(jq -r .eval_used_known "$EVAL2")
EVAL2_USED_UNKNOWN=$(jq -r .eval_used_unknown "$EVAL2")

assert_eq "$EVAL2_USED_KNOWN" 1000 "eval_used_known (eval_size=1000)"
assert_eq "$EVAL2_USED_UNKNOWN" 1000 "eval_used_unknown (eval_size=1000)"

echo "All assertions passed."

set +x

