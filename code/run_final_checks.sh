#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/venv-depth-checks/bin/activate"
DATA_ROOT="${1:-$HOME/CSC478-Expansion/data_expansion_52/transcg}"
CACHE_ROOT="$ROOT/cache/da3_standalone_fresh_v1"
mkdir -p results/final_checks_launch
LOG="results/final_checks_launch/run_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
STATUS="results/final_checks_launch/status.txt"
exec > >(tee -a "$LOG") 2>&1
STAGE="preflight"
trap 'printf "FAILED: %s (exit %s)\nLog: %s\n" "$STAGE" "$?" "$LOG" > "$STATUS"' ERR
stage() {
  STAGE="$1"
  printf 'RUNNING: %s\nLog: %s\n' "$STAGE" "$LOG" > "$STATUS"
  printf '\n[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$STAGE"
}
stage "verify existing TransCG timing inputs"
python -u code/31_time_pipeline.py --data-root "$DATA_ROOT" --grounding global --check-data
stage "prepare the pinned DA3 checkpoint outside timing"
python -u code/34_cache_transcg_da3.py --prepare-model-only
stage "generate separate 152-frame diagnostic priors"
python -u code/34_cache_transcg_da3.py --data-root "$DATA_ROOT" --cache-dir "$CACHE_ROOT"
stage "standalone DA3 analysis, labelled as a fresh diagnostic"
python -u code/32_check_da3_prior.py --data-root "$DATA_ROOT" --cache-dir "$CACHE_ROOT" --cache-kind fresh
stage "full-pipeline timing with global grounding"
python -u code/31_time_pipeline.py --data-root "$DATA_ROOT" --grounding global
stage "full-pipeline timing with AnchorD grounding"
python -u code/31_time_pipeline.py --data-root "$DATA_ROOT" --grounding anchord
stage "package supplementary measurements"
tar -czf results/final_checks_handoff.tar.gz \
  results/standalone_da3_fresh_v1 results/pipeline_timing_v1 \
  cache/da3_standalone_fresh_v1/identity.json \
  cache/da3_standalone_fresh_v1/receipt.json
sha256sum results/final_checks_handoff.tar.gz
printf 'COMPLETE: standalone diagnostic and both pipeline timings ready\nPackage: results/final_checks_handoff.tar.gz\nLog: %s\n' "$LOG" > "$STATUS"
cat "$STATUS"
