#!/usr/local/bin/bash
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=50g
#SBATCH --time=48:00:00
#SBATCH -c1
#SBATCH --output=output/dataset_categorization_Qwen2.5-7B_model1.txt
#SBATCH --job-name=dataset_categorization_Qwen2.5-7B

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"


#setenv HF_HOME "$HF_HOME"

module load cuda
module load nvidia

# LOAD YOUR PYTHON ENV:
source "$VENV"/bin/activate
#pip install flash_attn

# RUN YOUR PYTHON CODE:
python3 "$REPO_ROOT/scripts/run_slick_categorization.py" \
    --dataset_path "$DATA_DIR/entityquestions" \
    --output_dir "$DATA_DIR/categorized" \
    --models Qwen/Qwen2.5-7B \
    --batch_size 2048 \
    --num_samples 20 \
    --file_name categorized_entityquestions_20sampels_Qwen2.5-7B.parquet
#    --no_cache            # ignore and overwrite the resume cache
#    --num_exemplars_per_prompt 3
