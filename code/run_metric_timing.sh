#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$HOME/CSC478-Depth-Checks/venv-depth-checks/bin/activate"
export JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"
export HF_HUB_OFFLINE=1
DATA_ROOT="$HOME/CSC478-Expansion/data_expansion_52/transcg"
mkdir -p results/metric_timing_launch
exec 9>results/metric_timing_launch/.lock
flock -n 9 || { echo 'Timing launcher already running'; exit 1; }
NAME="timing_$(date -u +%Y%m%dT%H%M%SZ)_$$"
LOG="results/metric_timing_launch/$NAME.log"
STATUS="results/metric_timing_launch/status.txt"
exec > >(tee -a "$LOG") 2>&1
trap 'printf "FAILED: inspect retained log; no automatic publication\nLog: %s\n" "$LOG" > "$STATUS"' ERR
printf 'RUNNING: timing package and input checks\nLog: %s\n' "$LOG" > "$STATUS"
python -u code/45_verify_metric_timing.py --check-package
GPU_JOBS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
if [[ -n "${GPU_JOBS//[[:space:]]/}" ]]; then
  printf 'STOPPED: GPU compute processes already active\n%s\nLog: %s\n' "$GPU_JOBS" "$LOG" > "$STATUS"
  cat "$STATUS"
  exit 1
fi
python -u code/44_time_metric_pipeline.py --out "$NAME" --grounding global --data-root "$DATA_ROOT" --check-data
for GROUNDING in global anchord; do
  printf 'RUNNING: corrected full-pipeline timing, %s\nLog: %s\n' "$GROUNDING" "$LOG" > "$STATUS"
  python -u code/44_time_metric_pipeline.py --out "$NAME" --grounding "$GROUNDING" --data-root "$DATA_ROOT"
done
printf 'RUNNING: verify and package corrected timings\nLog: %s\n' "$LOG" > "$STATUS"
python -u code/45_verify_metric_timing.py --run "results/pipeline_timing_metric_v1/$NAME"
PACKAGE="results/metric_timing_launch/${NAME}_handoff.tar.gz"
tar -czf "$PACKAGE" "results/pipeline_timing_metric_v1/$NAME"
sha256sum "$PACKAGE"
printf 'COMPLETE: corrected timings and checks ready for private review\nPackage: %s\nLog: %s\n' "$PACKAGE" "$LOG" > "$STATUS"
cat "$STATUS"
