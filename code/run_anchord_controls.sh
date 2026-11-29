#!/bin/bash
# One command on the lab machine: AnchorD random-state control checks on the four pilot smoke frames.
# Run from the old lab project folder (the one with transcg-data/, venv/ and cache/):
#   unzip -o lab_controls.zip && bash lab_controls/run_anchord_controls.sh
# Later:  bash lab_controls/run_anchord_controls.sh status
# Everything new stays inside lab_controls/. The old code, data, cache and results are only read.
# This does NOT start the repeated-seed pilot.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"          # .../lab_controls
LAB="$(dirname "$HERE")"                       # the existing lab project folder
LOG="$HERE/controls.log"; PIDFILE="$HERE/controls.pid"; ZIP="$LAB/control_results.zip"
running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

if [ "${1:-}" = "status" ]; then
  if running; then echo "STILL RUNNING"; else echo "NOT RUNNING"; fi
  if [ -f "$LOG" ]; then grep -E '^(===|PASS|FAIL|\[|# |Traceback|[A-Za-z]*Error)|FINISHED' "$LOG" | tail -n 12 || true; fi
  if [ -f "$ZIP" ]; then echo "RESULTS READY: $ZIP"; fi
  exit 0
fi

if running; then echo "A run is already going. Use: bash lab_controls/run_anchord_controls.sh status"; exit 1; fi
DATA="$LAB/transcg-data/transcg"                # the folder that directly contains sceneN/
DEVICE="${ANCHORD_DEVICE:-cuda}"; SCALE="${ANCHORD_SCALE:-1.0}"   # overridden only to test this script without a GPU
for need in "$DATA" "$LAB/venv/bin/activate" "$LAB/cache/DA3MONO-LARGE"; do
  if [ ! -e "$need" ]; then echo "Missing $need. Put lab_controls.zip in the old lab project folder and run from there."; exit 1; fi
done

echo "[1/4] environment"
source "$LAB/venv/bin/activate"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
# without these, matching GPU runs differ slightly and the control checks fail (see ANCHORD_CONTROLS.md)
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0}"
export DATA DEVICE SCALE
echo "XLA_FLAGS=$XLA_FLAGS"
python -c "import os, jax, anchord, pandas
d = jax.devices()[0]
assert os.environ['DEVICE'] != 'cuda' or d.platform == 'gpu', 'jax cannot see the GPU'
print('device ok:', d.device_kind)"

echo "[2/4] logic tests (no GPU work)"
cd "$HERE/code"
python test_anchord_control.py

echo "[3/4] checking that every file the checks need is there"
python check_anchord_files.py "$DATA" "$LAB/cache" "$SCALE"

echo "[4/4] starting the control checks in the background"
NAME="smoke_$(date +%Y%m%d_%H%M%S)"
rm -f "$ZIP"
export NAME LAB ZIP HERE
nohup bash -c '
status=0
python 20_check_anchord_controls.py --out "$NAME" --device "$DEVICE" --scale "$SCALE" --data-root "$DATA" --cache-dir "$LAB/cache" || status=$?
cd "$HERE"
python -c "
import zipfile, glob, os
keep = [p for p in glob.glob(\"results/anchord_controlled/\" + os.environ[\"NAME\"] + \"/**/*\", recursive=True) if os.path.isfile(p) and not p.endswith(\".npz\")]
with zipfile.ZipFile(os.environ[\"ZIP\"], \"w\", zipfile.ZIP_DEFLATED) as z:
    for p in keep: z.write(p)
    z.write(\"controls.log\")
"
echo "FINISHED with exit code $status (0 = all checks passed). RESULTS READY: control_results.zip"
' > "$LOG" 2>&1 &
echo $! > "$PIDFILE"
echo
echo "Running. You can close VS Code / disconnect. Check on it with:"
echo "    bash lab_controls/run_anchord_controls.sh status"
