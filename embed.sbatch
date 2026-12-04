#!/bin/bash
#SBATCH -A naiss2026-4-2153-gpu
#SBATCH --job-name=lhh-embed
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

# Pipeline step 2: embed panels and captions, then report embedding statistics.
#   sbatch embed.sbatch                      # out/extract_panels -> out/embed, out/embedding_stats
# Arguments after the script name are passed to embed.py.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MODEL=${MODEL:-jinaai/jina-clip-v2}
export HF_HOME=${HF_HOME:-/nobackup/proj/disk/lhcsbi/personal/liju/hf_cache}
export UV_CACHE_DIR=/nobackup/proj/disk/lhcsbi/personal/liju/uv_cache

# Separate environment from the vLLM one: the model's own code needs transformers 4.
if [ ! -x .venv-embed/bin/python ]; then
    uv venv --python 3.12 .venv-embed
    uv pip install --python .venv-embed/bin/python torch "transformers>=4.48,<5" timm einops pillow numpy scikit-learn
fi
source .venv-embed/bin/activate

# Use the local copy made by download_model.sh on the login node when there is one.
SRC=$MODEL
LOCAL=${MODEL_ROOT:-/nobackup/proj/disk/lhcsbi/personal/liju/models}/$MODEL
[ -e "$LOCAL/.complete" ] && SRC=$LOCAL

python embed.py --model "$SRC" "$@"

# One-time reference: the same model on general photos (MS-COCO), if they are there.
if [ -e out/reference_coco/panels.jsonl ] && [ ! -e out/reference_coco/embed/meta.json ]; then
    python embed.py --model "$SRC" --panels out/reference_coco/panels.jsonl --out out/reference_coco/embed
fi
REF=""
[ -e out/reference_coco/embed/meta.json ] && REF="--reference out/reference_coco/embed"

python embedding_stats.py $REF
