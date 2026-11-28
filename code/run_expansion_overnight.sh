#!/usr/bin/env bash
# Runs only the frozen segmentation expansion. No depth experiments.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
run_dir="${EXPANSION_RUN_DIR:-results/expanded_52}"
mkdir -p "$run_dir"
log_file="$run_dir/overnight_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
status_file="$run_dir/overnight_status.txt"
stage="starting"
finish() {
  result=$?
  trap - EXIT
  if (( result == 0 )); then
    printf 'COMPLETE: masks and both cohort reports are ready.\nLog: %s\n' "$log_file" | tee "$status_file"
  else
    printf 'FAILED: stage=%s exit=%s\nLog: %s\n' "$stage" "$result" "$log_file" | tee "$status_file"
  fi
  exit "$result"
}
trap finish EXIT
exec > >(tee -a "$log_file") 2>&1

step() {
  stage="$1"
  shift
  printf 'RUNNING: %s\nLog: %s\n' "$stage" "$log_file" > "$status_file"
  printf '\n[%s] %s\n' "$(date -u +%FT%TZ)" "$stage"
  "$@"
}

step "activate existing venv" source "${EXPANSION_VENV:-$HOME/CSC478-Transparent-Depth/venv}/bin/activate"
step "CUDA check" python -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0), flush=True); assert (torch.ones(2, device='cuda') + 1).tolist() == [2.0, 2.0]"
step "download isolated dataset" python -u code/13_prepare_expansion.py --download
step "verify dataset and preserved pilot" python code/13_prepare_expansion.py --verify
step "check inference inputs" bash code/run_expansion_masks.sh --check-data
step "two-frame inference test" bash code/run_expansion_masks.sh --limit 2
step "full frozen mask batch" bash code/run_expansion_masks.sh
step "new-39 and all-52 reports" python code/14_summarize_expansion.py
