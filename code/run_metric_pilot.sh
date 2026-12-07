#!/usr/bin/env bash
# Corrected L515 pilot only. Stable name permits restart after interruption.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f PRIVATE_PILOT_PACKAGE.json ]]; then
  python3 code/check_metric_pilot_package.py
fi
source "$HOME/CSC478-Depth-Checks/venv-depth-checks/bin/activate"
NAME="${1:-l515_pilot_v1}"
SMOKE="${2:-$HOME/CSC478-Metric-Smoke/results/transcg_metric_v1/smoke_20261207T030752Z_210531}"
DATA_ROOT="$HOME/CSC478-Expansion/data_expansion_52/transcg"
CACHE_ROOT="$HOME/CSC478-Depth-Checks/cache/da3_standalone_fresh_v1"
export JAX_ENABLE_X64=true
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"
export HF_HUB_OFFLINE=1
mkdir -p results/metric_pilot_launch
exec 9>results/metric_pilot_launch/.launch.lock
flock -n 9 || { echo 'Another pilot launcher is already running in this checkout'; exit 1; }
LOG="results/metric_pilot_launch/run_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
STATUS="results/metric_pilot_launch/status.txt"
exec > >(tee -a "$LOG") 2>&1
trap 'printf "FAILED: evidence retained; inspect log, then resume with the same run name\nRun: %s\nLog: %s\n" "$NAME" "$LOG" > "$STATUS"' ERR
printf 'RUNNING: frozen inputs, passing smoke and storage preflight\nRun: %s\nLog: %s\n' "$NAME" "$LOG" > "$STATUS"
GPU_JOBS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
if [[ -n "${GPU_JOBS//[[:space:]]/}" ]]; then
  printf 'Compute jobs already use this GPU (PIDs below). No pilot inference started.\n%s\n' "$GPU_JOBS"
  printf 'STOPPED: GPU compute jobs already running; no pilot inference started\nLog: %s\n' "$LOG" > "$STATUS"
  exit 1
fi
python -u code/41_run_transcg_metric_pilot.py --check-inputs --out "$NAME" --smoke-run "$SMOKE" \
  --data-root "$DATA_ROOT" --cache-dir "$CACHE_ROOT"
python - "$NAME" <<'PY'
import math
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0, 'code')
from metric_pilot_support import output_path
import anchord_control as ac
out = output_path(Path.cwd(), sys.argv[1])
# Only the runner repairs an incomplete final ledger line. This in-memory count
# ignores the final partial line without modifying it.
path = out / 'rows.jsonl'
data = path.read_bytes() if path.exists() else b''
done = data.count(b'\n')
remaining = 1520 - done
if not 0 <= remaining <= 1520:
    raise ValueError('Invalid pilot row count')
required = max(1_000_000_000, math.ceil(8_000_000_000 * remaining / 1520))
home = Path.home()
used = int(subprocess.check_output(['du', '-sb', str(home)], text=True).split()[0])
quota_headroom = 30_000_000_000 - used
disk_free = shutil.disk_usage(out.parent if out.parent.exists() else Path.cwd()).free
print(f'Home apparent size: {used / 1e9:.2f} GB; announced-quota headroom: {quota_headroom / 1e9:.2f} GB')
print(f'Required estimate: {required / 1e9:.2f} GB; filesystem free: {disk_free / 1e9:.2f} GB')
if min(quota_headroom, disk_free) < required:
    raise SystemExit('Insufficient estimated storage. No data removed and no inference started. Review storage first.')
PY
printf 'RUNNING: corrected L515 pilot, 1520 total calls (resumable)\nRun: %s\nLog: %s\n' "$NAME" "$LOG" > "$STATUS"
python -u code/41_run_transcg_metric_pilot.py --out "$NAME" --smoke-run "$SMOKE" \
  --data-root "$DATA_ROOT" --cache-dir "$CACHE_ROOT"
printf 'RUNNING: full saved-array review and corrected CPU comparisons\nRun: %s\nLog: %s\n' "$NAME" "$LOG" > "$STATUS"
python -u code/42_analyze_transcg_metric_pilot.py --run "results/transcg_metric_pilot_v1/$NAME"
python - "$NAME" <<'PY'
import json
from pathlib import Path
import sys
import tarfile
sys.path.insert(0, 'code')
from metric_pilot_support import output_path
out = output_path(Path.cwd(), sys.argv[1])
package = Path('results/metric_pilot_launch/metadata_handoff.tar.gz')
temporary = package.with_suffix('.tmp')
with tarfile.open(temporary, 'w:gz') as archive:
    for path in sorted(out.iterdir()):
        if path.is_file() and path.suffix in ('.json', '.jsonl', '.csv', '.md'):
            archive.add(path, arcname='pilot/' + path.name)
temporary.replace(package)
print(f'Metadata handoff: {package}; full input/depth arrays remain in {out}')
PY
sha256sum results/metric_pilot_launch/metadata_handoff.tar.gz
printf 'COMPLETE: corrected L515 pilot and analysis ready for private review\nRun: %s\nPackage: results/metric_pilot_launch/metadata_handoff.tar.gz\nFull arrays: results/transcg_metric_pilot_v1/%s\nLog: %s\n' "$NAME" "$NAME" "$LOG" > "$STATUS"
cat "$STATUS"
