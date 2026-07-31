#!/usr/local/bin/bash
#SBATCH --job-name=layer-sim
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=40g
#SBATCH --time=12:00:00
#SBATCH -c1
#SBATCH --array=0-2
#SBATCH --output=output/layer_sim_%A_%a.txt
#SBATCH --job-name=layer_sim

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"




echo "=== SLURM BATCH ARRAY DEBUG INFO ==="
echo "SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_JOB_ID"
echo "SLURM_ARRAY_TASK_ID: $SLURM_ARRAY_TASK_ID"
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
export PYTHONUNBUFFERED=1

# --- Config ---
BASE="$REPO_ROOT"
SCRIPT="${BASE}/analysis/semantic_similarity.py"
DATA_DIR="${BASE}/dataset_categorized"
SYNTH_DIR="${DATA_DIR}/synthetic_4x500k"
OUT_BASE="$OUTPUT_DIR/layer_sim"

EQ_PARQUET="${DATA_DIR}/categorized_entityquestions_Qwen2_5.parquet"
TOKENMIX_PARQUET="${SYNTH_DIR}/synthetic_p17_tokenmix_places_real_countries_500k.parquet"
TOKENMIX1_PARQUET="${SYNTH_DIR}/synthetic_p17_tokenmix1noise_places_real_countries_100k.parquet"
TOKENMIX2_PARQUET="${SYNTH_DIR}/synthetic_p17_tokenmix2noise_places_real_countries_100k.parquet"
UUID_PARQUET="${SYNTH_DIR}/synthetic_p17_uuid_places_tokenmix_countries_500k.parquet"

# --- Per-task config: sweep model + sample size ---
# task 0 : Qwen2.5-1.5B, n=2000 (primary rebuttal figure)
# task 1 : Qwen2.5-1.5B, n=5000 (denser/cleaner cosine + probe stats)
# task 2 : Qwen2.5-1.5B, n=2000, seed=1 (sanity-check robustness to sample)
case "${SLURM_ARRAY_TASK_ID}" in
  0)
    MODEL="Qwen/Qwen2.5-1.5B"
    N_PER_GROUP=2000
    SEED=0
    TAG="qwen2p5-1p5b_n2k_s0"
    ;;
  1)
    MODEL="Qwen/Qwen2.5-1.5B"
    N_PER_GROUP=5000
    SEED=0
    TAG="qwen2p5-1p5b_n5k_s0"
    ;;
  2)
    MODEL="Qwen/Qwen2.5-1.5B"
    N_PER_GROUP=2000
    SEED=1
    TAG="qwen2p5-1p5b_n2k_s1"
    ;;
  *)
    echo "unknown SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"; exit 1 ;;
esac

OUT_DIR="${OUT_BASE}/${TAG}"
mkdir -p "${OUT_DIR}"

echo "=== RUN CONFIG ==="
echo "MODEL=${MODEL}"
echo "N_PER_GROUP=${N_PER_GROUP}"
echo "SEED=${SEED}"
echo "OUT_DIR=${OUT_DIR}"


python "${SCRIPT}" all \
  --output_dir  "${OUT_DIR}" \
  --model_name  "${MODEL}" \
  --eq_parquet  "${EQ_PARQUET}" \
  --synth_group "tokenmix=${TOKENMIX_PARQUET}" \
  --synth_group "tokenmix1noise=${TOKENMIX1_PARQUET}" \
  --synth_group "tokenmix2noise=${TOKENMIX2_PARQUET}" \
  --synth_group "uuid=${UUID_PARQUET}" \
  --n_per_group "${N_PER_GROUP}" \
  --n_neg       "${N_PER_GROUP}" \
  --batch_size  64 \
  --seed        "${SEED}"


echo "=== DONE ==="
