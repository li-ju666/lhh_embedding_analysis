#!/bin/bash
#SBATCH -A naiss2026-4-2153-gpu
#SBATCH --job-name=lhh-cluster
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

# Pipeline step 3: cluster the step-2 embeddings (out/embed -> out/cluster/clusters.jsonl).
#   sbatch cluster.sbatch
# Arguments after the script name are passed to cluster.py.
# Runs on a GPU node only because that is where the Python environment works; no GPU is used.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export UV_CACHE_DIR=/nobackup/proj/disk/lhcsbi/personal/liju/uv_cache

source .venv-embed/bin/activate
python -c "import umap" 2>/dev/null || uv pip install --python .venv-embed/bin/python umap-learn

python cluster.py "$@"
