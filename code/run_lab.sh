#!/bin/bash
# One command on the lab machine. Run it from the OLD lab_package folder (or a folder laid out like it):
#   unzip -o lab_update.zip && bash lab_update/run_lab.sh
# Later:  bash lab_update/run_lab.sh status
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"          # .../lab_update
ROOT="$(dirname "$HERE")"                      # .../lab_package
cd "$ROOT"
LOG="$ROOT/mask_study.log"; PIDFILE="$ROOT/mask_study.pid"
running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

if [ "${1:-}" = "status" ]; then
  if running; then echo "STILL RUNNING"; else echo "NOT RUNNING"; fi
  if [ -f "$LOG" ]; then tail -n 5 "$LOG"; fi
  if [ -f "$ROOT/mask_study_results.zip" ]; then echo "RESULTS READY: $ROOT/mask_study_results.zip"; fi
  exit 0
fi

if running; then echo "A run is already going. Use: bash lab_update/run_lab.sh status"; exit 1; fi
if [ ! -d transcg-data ] || [ ! -f manifest.json ]; then
  echo "Run this inside the old lab_package folder (it needs transcg-data/ and manifest.json). You are in: $ROOT"; exit 1
fi

echo "[1/4] environment"
if [ ! -f venv/bin/activate ]; then
  echo "no venv/ here; run 'bash setup_lab.sh cu126' first (match the CUDA version from nvidia-smi)"; exit 1
fi
source venv/bin/activate
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c "import torch, jax, anchord, depth_anything_3, tabulate
assert torch.cuda.is_available(), 'torch cannot see the GPU'
assert jax.devices()[0].platform == 'gpu', 'jax cannot see the GPU'
print('GPU ok:', torch.cuda.get_device_name(0))"

echo "[2/4] updating code (old code is backed up first)"
BACKUP="code_backup_$(date +%Y%m%d_%H%M%S)"
cp -r code "$BACKUP"
cp "$HERE"/code/* code/
echo "backup in $BACKUP. Files that differed from the old copy:"
diff -rq "$BACKUP" code -x __pycache__ || true

echo "[3/4] preflight: 3 frames must match your earlier results"
cd code
python test_stats.py
python 09_make_perturbed_masks.py > /dev/null
NAME="preflight_$(date +%Y%m%d_%H%M%S)"
python 05_run_all_da3.py --device cuda --mask-dir ../masks/gt --limit 3 --out "$NAME"
python check_preflight.py "$NAME"

echo "[4/4] starting the full study in the background"
nohup bash -c 'bash run_mask_study.sh && cd .. && python -c "
import zipfile, glob
with zipfile.ZipFile(\"mask_study_results.zip\", \"w\", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(\"results/all_gt_*\") + glob.glob(\"results/mask_study/*\"): z.write(p)
print(\"RESULTS READY: mask_study_results.zip\")
"' > "$LOG" 2>&1 &
echo $! > "$PIDFILE"
echo
echo "Running. You can close VS Code / disconnect. Check on it with:"
echo "    bash lab_update/run_lab.sh status"
echo "If it stops early, run the same first command again; finished frames are skipped."
