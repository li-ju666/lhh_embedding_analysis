#!/bin/bash
# Zip the explorer for someone without access to the cluster (no full-size crops, ~100 MB).
# They unzip it and double-click index.html.
set -euo pipefail
cd "$(dirname "$0")/out"
rm -f lhh_explorer.zip
zip -rq lhh_explorer.zip explorer/index.html explorer/data.js explorer/thumbs
echo "wrote $(pwd)/lhh_explorer.zip ($(du -h lhh_explorer.zip | cut -f1))"
