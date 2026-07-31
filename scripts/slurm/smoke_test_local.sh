#!/usr/local/bin/bash
#SBATCH --job-name=smoke_selfdistill
#SBATCH --gres=gg:g4:3
#SBATCH --mem=80g
#SBATCH --time=01:00:00
#SBATCH -c4
#SBATCH --output=output/smoke_selfdistill.txt

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"


echo "=== SMOKE TEST ENV ==="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_GPUS_PER_NODE: $SLURM_GPUS_PER_NODE"
echo "HOSTNAME: $(hostname)"

module load cuda
module load nvidia

# Derive CUDA_HOME explicitly (torchrun workers don't inherit module env)
if [ -z "$CUDA_HOME" ]; then
    _nvcc=$(which nvcc 2>/dev/null)
    if [ -n "$_nvcc" ]; then
        export CUDA_HOME=$(dirname $(dirname $(realpath "$_nvcc")))
    fi
fi
if [ -z "$CUDA_HOME" ] && [ -d "/usr/local/APP/nvidia/cuda/12.8.1" ]; then
    export CUDA_HOME=/usr/local/APP/nvidia/cuda/12.8.1
fi
echo "CUDA_HOME: $CUDA_HOME"

nvidia-smi
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

source "$VENV"/bin/activate

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export SLURM_GPUS_PER_NODE=3

# Suppress deprecated NCCL var warning
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

set -x

torchrun --nproc_per_node=3 --master-addr=127.0.0.1 --master-port=29501 \
    "$REPO_ROOT/tools/smoke_test_selfdistill.py"

set +x
echo "=== SMOKE TEST DONE ==="
