#!/usr/bin/env bash
# Activate the existing lab venv before running this script.
set -euo pipefail
cd "$(dirname "$0")/.."
python -u code/11_predict_masks.py \
  --prompt glass --dilate 3 --box-threshold 0.30 --text-threshold 0.25 \
  --manifest manifests/transcg_52.json \
  --data-root data_expansion_52/transcg \
  --output-name expanded_52_glass_dilate3 \
  --protocol manifests/transcg_52_protocol.json "$@"
