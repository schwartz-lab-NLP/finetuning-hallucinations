#!/usr/local/bin/bash
#SBATCH --job-name=smoke_test_parameter_counting
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=60g
#SBATCH --time=1:00:00
#SBATCH -c2
#SBATCH --output=output/smoke_test_%j.log
#SBATCH --error=output/smoke_test_%j.err

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"


exec 1>>"$OUTPUT_DIR"/smoke_test_${SLURM_JOB_ID}.log 2>&1

echo "=== SLURM SMOKE TEST DEBUG INFO ==="
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-'unset'}"
echo "SLURM_GPUS_PER_NODE: ${SLURM_GPUS_PER_NODE:-'unset'}"
echo "SLURM_NNODES: ${SLURM_NNODES:-'unset'}"
echo "SLURM_PROCID: ${SLURM_PROCID:-'unset'}"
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
export CUDA_VISIBLE_DEVICES=0

set -x

echo "Starting smoke test at $(date)"

python3 "$REPO_ROOT/tools/cluster_smoke_test.py"

echo "Smoke test completed at $(date)"

set +x
echo "✅ Smoke test completed successfully!"
