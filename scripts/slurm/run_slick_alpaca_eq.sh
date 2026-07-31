#!/usr/local/bin/bash
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL
#SBATCH --gres=gg:g4:1
#SBATCH --mem=50g
#SBATCH --time=24:00:00
#SBATCH -c1
#SBATCH --output=output/slick_classify_alpaca_eq_qa_Qwen2.5-1.5B.txt
#SBATCH --job-name=slick_classify_alpaca_eq_qa_Qwen2.5-1.5B

# ---- project paths (see scripts/slurm/_env.sh) ------------------------------
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_env.sh"


module load cuda
module load nvidia

# LOAD YOUR PYTHON ENV:
source "$VENV"/bin/activate

# RUN YOUR PYTHON CODE:
#   --input_parquet : pre-built EQ-style QA pairs extracted from Alpaca
#     (columns: eq_question / eq_answer / wikidata_relation / eq_skipped)
#   --file_name     : output parquet under --output_dir
#   --dataset_path  : kept for the few-shot exemplar pool (still loads EQ JSON for exemplars)
python3 "$REPO_ROOT/scripts/run_slick_categorization.py" \
    --input_parquet "$DATA_DIR/categorized"/synthetic_4x500k/alpaca_classified_full_with_eq.parquet \
    --dataset_path "$DATA_DIR/entityquestions" \
    --output_dir "$DATA_DIR/categorized" \
    --models Qwen/Qwen2.5-1.5B \
    --batch_size 2048 \
    --num_samples 20 \
    --num_exemplars_per_prompt 5 \
    --file_name slick_categorized_alpaca_eq_qa_Qwen2.5-1.5B_full.parquet
#    --question_col eq_question \
#    --answer_col eq_answer \
#    --relation_col wikidata_relation \
#    --skip_col eq_skipped \
#    --no_cache \
#    --use_wandb \
#    --wandb_project slick-alpaca-eq
