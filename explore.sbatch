#!/bin/bash
#SBATCH -A naiss2026-4-2153-gpu
#SBATCH --job-name=lhh-explore
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

# Pipeline step 4: build the data for the web page (docs/data.js) from the step-3 clusters.
#   sbatch explore.sbatch --images <address the panel images are served from>
# Runs on a GPU node only because that is where the Python environment works; no GPU is used.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export UV_CACHE_DIR=/nobackup/proj/disk/lhcsbi/personal/liju/uv_cache

source .venv-embed/bin/activate
python -c "import umap" 2>/dev/null || uv pip install --python .venv-embed/bin/python umap-learn

python explore.py "$@"
