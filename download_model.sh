#!/bin/bash
# Download a Hugging Face model to local disk from the LOGIN node (downloads from
# the GPU nodes stall). extract.sbatch serves the local copy when it exists.
#   ./download_model.sh Qwen/Qwen3-VL-8B-Instruct
#   ./download_model.sh jinaai/jina-clip-v2 'onnx/|pytorch_model.bin'   # skip files matching a regex
set -euo pipefail
MODEL=${1:?usage: download_model.sh <org/name> [regex of files to skip]}
SKIP=${2:-^$}
DEST=${MODEL_ROOT:-/nobackup/proj/disk/lhcsbi/personal/liju/models}/$MODEL
mkdir -p "$DEST"
curl -sf "https://huggingface.co/api/models/$MODEL" \
    | python3 -c 'import json,sys; print("\n".join(s["rfilename"] for s in json.load(sys.stdin)["siblings"]))' \
    | grep -Ev "$SKIP" \
    | xargs -P 4 -I{} curl -sfL --create-dirs -C - --retry 5 -o "$DEST/{}" "https://huggingface.co/$MODEL/resolve/main/{}"
touch "$DEST/.complete"
echo "done: $DEST ($(du -sh "$DEST" | cut -f1))"
