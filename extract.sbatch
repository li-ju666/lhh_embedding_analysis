#!/bin/bash
#SBATCH -A naiss2026-4-2153-gpu
#SBATCH --job-name=lhh-extract
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

# Pipeline step 1: start the vision model and extract panels and captions (-> out/extract_panels).
#   sbatch extract.sbatch
# Arguments after the script name are passed to extract_panels.py.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
PORT=${PORT:-8000}
export HF_HOME=${HF_HOME:-/nobackup/proj/disk/lhcsbi/personal/liju/hf_cache}
# ~/.bashrc points UV_CACHE_DIR at a project directory that no longer exists.
export UV_CACHE_DIR=/nobackup/proj/disk/lhcsbi/personal/liju/uv_cache

# The GPU nodes are aarch64 and the login node is x86_64, so the environment
# has to be built here, on a compute node. It is created once and then reused.
if [ ! -x .venv/bin/vllm ]; then
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python vllm openai pillow
fi
source .venv/bin/activate

# Serve the local copy made by download_model.sh on the login node when there
# is one: downloading weights from the GPU nodes stalls.
SRC=$MODEL
LOCAL=${MODEL_ROOT:-/nobackup/proj/disk/lhcsbi/personal/liju/models}/$MODEL
[ -e "$LOCAL/.complete" ] && SRC=$LOCAL

vllm serve "$SRC" --served-model-name "$MODEL" --port "$PORT" --max-model-len 8192 > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

echo "waiting for vLLM to load $MODEL ..."
until curl -sf "http://localhost:$PORT/health" > /dev/null; do
    kill -0 $SERVER 2>/dev/null || { echo "vLLM exited; see logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
    sleep 10
done

python extract_panels.py --base-url "http://localhost:$PORT/v1" --model "$MODEL" "$@"
