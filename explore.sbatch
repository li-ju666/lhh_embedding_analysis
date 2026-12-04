#!/bin/bash
#SBATCH -A naiss2026-4-2153-gpu
#SBATCH --job-name=lhh-explore
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

# Build the data for the cluster explorer (docs/data.js) from out/embed and out/embedding_stats.
#   sbatch explore.sbatch
# Runs on a GPU node only because that is where the Python environment works; no GPU is used.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export UV_CACHE_DIR=/nobackup/proj/disk/lhcsbi/personal/liju/uv_cache

source .venv-embed/bin/activate
python -c "import umap" 2>/dev/null || uv pip install --python .venv-embed/bin/python umap-learn

python explore.py "$@"
