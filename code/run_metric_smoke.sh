#!/usr/bin/env bash
# Prepared locally for review. Runs smoke controls only; no full pilot is launched.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$HOME/CSC478-Depth-Checks/venv-depth-checks/bin/activate"
DATA_ROOT="${1:-$HOME/CSC478-Expansion/data_expansion_52/transcg}"
CACHE_ROOT="$HOME/CSC478-Depth-Checks/cache/da3_standalone_fresh_v1"
export JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"
export HF_HUB_OFFLINE=1
mkdir -p results/metric_smoke_launch
NAME="smoke_$(date -u +%Y%m%dT%H%M%SZ)_$$"
LOG="results/metric_smoke_launch/$NAME.log"
STATUS="results/metric_smoke_launch/status.txt"
exec > >(tee -a "$LOG") 2>&1
trap 'printf "FAILED: inspect the log; no full pilot started\nLog: %s\n" "$LOG" > "$STATUS"' ERR
printf 'RUNNING: corrected-unit input check\nLog: %s\n' "$LOG" > "$STATUS"
python -u code/39_run_transcg_metric_smoke.py --check-inputs --out "$NAME/check" \
  --data-root "$DATA_ROOT" --cache-dir "$CACHE_ROOT"
printf 'RUNNING: 72 corrected-unit smoke calls\nLog: %s\n' "$LOG" > "$STATUS"
set +e
python -u code/40_check_metric_smoke.py --out "$NAME" --data-root "$DATA_ROOT" --cache-dir "$CACHE_ROOT"
RUN_STATUS=$?
set -e
PACKAGE="results/metric_smoke_launch/${NAME}_handoff.tar.gz"
tar -czf "$PACKAGE" "results/transcg_metric_v1/$NAME"
sha256sum "$PACKAGE"
if [ "$RUN_STATUS" -eq 0 ]; then
  printf 'COMPLETE: corrected-unit smoke controls passed; review before further runs\nPackage: %s\nLog: %s\n' "$PACKAGE" "$LOG" > "$STATUS"
else
  printf 'FAILED: inspect retained evidence; no full pilot started\nPackage: %s\nLog: %s\n' "$PACKAGE" "$LOG" > "$STATUS"
fi
cat "$STATUS"
exit "$RUN_STATUS"
