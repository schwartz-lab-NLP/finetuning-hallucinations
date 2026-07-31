#!/bin/bash
# Shared paths for every SLURM script in this directory.
#
# Everything is overridable from the environment, so the usual workflow is:
#
#     export VENV=/path/to/your/venv
#     export DATA_DIR=/path/to/large/data
#     sbatch scripts/slurm/run_experiment.sh
#
# Defaults assume the repository is self-contained and you submit jobs from
# the repository root.

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export REPO_ROOT

# Python environment (see requirements.txt).
export VENV="${VENV:-$REPO_ROOT/venv}"

# Inputs. DATA_DIR holds the EntityQuestions splits under entityquestions/,
# the SliCK-categorised parquets under categorized/, and any synthetic sets.
export DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"

# Outputs. OUTPUT_DIR collects SLURM logs, RESULTS_DIR the metric dumps and
# figures. SCRATCH_DIR is for anything large and disposable (top-k caches,
# hidden-state caches); point it at fast scratch storage if you have it.
export OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/output}"
export RESULTS_DIR="${RESULTS_DIR:-$REPO_ROOT/results}"
export SCRATCH_DIR="${SCRATCH_DIR:-$REPO_ROOT/scratch}"
export MODEL_DIR="${MODEL_DIR:-$REPO_ROOT/models}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-$REPO_ROOT/checkpoints}"

mkdir -p "$OUTPUT_DIR" "$RESULTS_DIR" "$SCRATCH_DIR"

# Credentials are never stored in the repository. Export these yourself if you
# want Weights & Biases logging or the AlpacaEval LLM judge:
#   export WANDB_API_KEY=...
#   export TOGETHER_API_KEY=...
