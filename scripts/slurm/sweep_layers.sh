#!/usr/local/bin/bash
#SBATCH --job-name=hallucinations_qwen2_7b_layer_slices_dynamic
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=60g
#SBATCH --time=48:00:00
#SBATCH -c2
#SBATCH --output=output/layer_slices_dynamic_%A_%a.log
#SBATCH --error=output/layer_slices_dynamic_%A_%a.err
#SBATCH --array=0-4  # 5 jobs (0..4) → 5 slices of 20% each

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"


# Stream stdout/stderr into a single log file
exec 1>>"$OUTPUT_DIR"/layer_slices_dynamic_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log 2>&1

echo "=== SLURM BATCH ARRAY DEBUG INFO ==="
echo "SLURM_ARRAY_JOB_ID: ${SLURM_ARRAY_JOB_ID:-NA}"
echo "SLURM_ARRAY_TASK_ID: ${SLURM_ARRAY_TASK_ID:-NA}"
echo "SLURM_GPUS_PER_NODE: ${SLURM_GPUS_PER_NODE:-NA}"
echo "SLURM_NNODES: ${SLURM_NNODES:-NA}"
echo "SLURM_PROCID: ${SLURM_PROCID:-NA}"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-NA}"
echo "Current directory: $(pwd)"
echo "=== END DEBUG INFO ==="

# Load CUDA modules
module load cuda
module load nvidia

# Verify CUDA is available
echo "=== CUDA VERIFICATION ==="
nvidia-smi || true
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "=== END CUDA VERIFICATION ==="

# Activate venv
source "$VENV"/bin/activate

# CUDA settings
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

# Wandb auth
# NOTE: export this in your own environment; never commit credentials.
#   export WANDB_API_KEY="..."

# =============================================================================
# DYNAMIC LAYER SLICE CONFIGURATION
# =============================================================================

# Model configuration
MODEL_NAME="Qwen/Qwen2-7B"
NUM_SLICES=5  # Number of slices (jobs)
SLICE_INDEX=${SLURM_ARRAY_TASK_ID}

# Function to get model layer count dynamically
get_model_layer_count() {
    local model_name="$1"

    # Create a temporary Python script to get layer count
    cat > /tmp/get_layer_count.py << 'EOF'
import torch
from transformers import AutoConfig
import sys

def get_layer_count(model_name):
    try:
        config = AutoConfig.from_pretrained(model_name)
        if hasattr(config, 'num_hidden_layers'):
            return config.num_hidden_layers
        elif hasattr(config, 'n_layer'):
            return config.n_layer
        elif hasattr(config, 'num_layers'):
            return config.num_layers
        else:
            print(f"ERROR: Could not find layer count in config for {model_name}", file=sys.stderr)
            print(f"Available config attributes: {dir(config)}", file=sys.stderr)
            return None
    except Exception as e:
        print(f"ERROR: Failed to load config for {model_name}: {e}", file=sys.stderr)
        return None

if __name__ == "__main__":
    model_name = sys.argv[1]
    layer_count = get_layer_count(model_name)
    if layer_count is not None:
        print(layer_count, flush=True)  # Only output the layer count to stdout
    else:
        sys.exit(1)
EOF

    # Run the script to get layer count (redirect stderr to avoid mixing with output)
    layer_count=$(python3 /tmp/get_layer_count.py "$model_name" 2>/dev/null)

    if [ $? -eq 0 ] && [ -n "$layer_count" ]; then
        echo "$layer_count"
    else
        # Fallback to common layer counts based on model name
        if [[ "$model_name" == *"Qwen2-7B"* ]]; then
            echo "32"
        elif [[ "$model_name" == *"Qwen2-1.5B"* ]]; then
            echo "24"
        elif [[ "$model_name" == *"Qwen2-0.5B"* ]]; then
            echo "16"
        else
            echo "32"  # Default fallback
        fi
    fi

    # Clean up
    rm -f /tmp/get_layer_count.py
}

# Get the actual layer count for the model
echo "🔍 Getting layer count for model: ${MODEL_NAME}"
TOTAL_LAYERS=$(get_model_layer_count "$MODEL_NAME")
echo "✅ Detected ${TOTAL_LAYERS} layers for model ${MODEL_NAME}"

if [ -z "$TOTAL_LAYERS" ] || [ "$TOTAL_LAYERS" -le 0 ]; then
    echo "❌ ERROR: Invalid layer count: '${TOTAL_LAYERS}'"
    exit 1
fi

# Calculate layer slices (20% each)
LAYERS_PER_SLICE=$((TOTAL_LAYERS / NUM_SLICES))
REMAINDER=$((TOTAL_LAYERS % NUM_SLICES))

# Calculate start and end layers for this slice
if [ $SLICE_INDEX -lt $REMAINDER ]; then
    # Distribute remainder across first slices
    START_LAYER=$((SLICE_INDEX * LAYERS_PER_SLICE + SLICE_INDEX))
    END_LAYER=$((START_LAYER + LAYERS_PER_SLICE))
else
    # Later slices get the base layer count
    START_LAYER=$((SLICE_INDEX * LAYERS_PER_SLICE + REMAINDER))
    END_LAYER=$((START_LAYER + LAYERS_PER_SLICE - 1))
fi

# Validate the layer range
if [ "$START_LAYER" -gt "$END_LAYER" ] || [ "$START_LAYER" -lt 0 ] || [ "$END_LAYER" -ge "$TOTAL_LAYERS" ]; then
    echo "❌ ERROR: Invalid layer range calculated: ${START_LAYER}-${END_LAYER}"
    echo "   Total layers: ${TOTAL_LAYERS}, Slice index: ${SLICE_INDEX}"
    exit 1
fi

# Create layer range for this slice
echo "🔧 Creating layer range: seq -s ',' ${START_LAYER} ${END_LAYER}"
LAYER_RANGE=$(seq -s ',' $START_LAYER $END_LAYER)
echo "🔧 Layer range result: '${LAYER_RANGE}'"

# Remove trailing comma if present
LAYER_RANGE=${LAYER_RANGE%,}
echo "🔧 Layer range after cleanup: '${LAYER_RANGE}'"

# Validate the layer range is not empty
if [ -z "$LAYER_RANGE" ]; then
    echo "❌ ERROR: Empty layer range generated for slice ${SLICE_INDEX}"
    echo "   Start layer: ${START_LAYER}, End layer: ${END_LAYER}"
    exit 1
fi

# Additional validation - check for invalid characters
if [[ "$LAYER_RANGE" == *"--"* ]]; then
    echo "❌ ERROR: Invalid layer range contains '--': '${LAYER_RANGE}'"
    echo "   This suggests an issue with the seq command or arithmetic"
    echo "   Start layer: ${START_LAYER}, End layer: ${END_LAYER}"
    exit 1
fi

echo "=== DYNAMIC LAYER SLICE CONFIGURATION ==="
echo "Model: ${MODEL_NAME}"
echo "Total layers detected: ${TOTAL_LAYERS}"
echo "Number of slices: ${NUM_SLICES}"
echo "Layers per slice: ${LAYERS_PER_SLICE}"
echo "Remainder layers: ${REMAINDER}"
echo "Slice index: ${SLICE_INDEX}/${NUM_SLICES}"
echo "Layer range: ${START_LAYER}-${END_LAYER}"
echo "Layer list: ${LAYER_RANGE}"
echo "=== END LAYER SLICE CONFIGURATION ==="

# Experiment configuration
TRAINING_SIZE=5000
EPOCHS=100
BATCH_SIZE=128
LEARNING_RATE="1e-5"
KNOWN_RATIO=0.5
WANDB_PROJECT="hallucination-research-layers-ablations"
WANDB_RUN_PREFIX="qwen2-7b-layer-slice"

set -x

# Run experiment with LoRA on specific layer slice
python3 "$REPO_ROOT/scripts/run_experiment.py" \
  --model_name "${MODEL_NAME}" \
  --classified_dataset "$DATA_DIR/categorized/categorized_entityquestions_Qwen_Qwen2-7B_chunked_with_splits_with_1.5b_category.parquet" \
  --output_dir "./results/layer_slice_${SLICE_INDEX}_of_${NUM_SLICES}_$(date +%Y%m%d_%H%M%S)" \
  --known_ratio ${KNOWN_RATIO} \
  --epochs ${EPOCHS} \
  --batch_size ${BATCH_SIZE} \
  --plot_results \
  --use_wandb \
  --eval_size all \
  --learning_rate ${LEARNING_RATE} \
  --wandb_project "${WANDB_PROJECT}" \
  --wandb_run_name "${WANDB_RUN_PREFIX}-${SLICE_INDEX}-of-${NUM_SLICES}-layers-${START_LAYER}-${END_LAYER}" \
  --training_size ${TRAINING_SIZE} \
  --projection_layers_config "{\"q_proj\": [-1], \"k_proj\": [-1], \"v_proj\": [-1], \"o_proj\": [], \"gate_proj\": [${LAYER_RANGE}], \"up_proj\": [${LAYER_RANGE}], \"down_proj\": [${LAYER_RANGE}]}"

set +x
echo "✅ Experiment completed at $(date) for layer slice ${SLICE_INDEX}/${NUM_SLICES} (layers ${START_LAYER}-${END_LAYER})"
