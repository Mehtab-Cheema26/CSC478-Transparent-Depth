#!/bin/bash
# Lab GPU: perturbed-mask study. Run from code/ with the venv active. Resumable: just rerun it.
#   nohup bash run_mask_study.sh > mask_study.log 2>&1 &
# F is skipped because AnchorD without a mask is unchanged from the oracle run.
set -euo pipefail
python test_stats.py
python 09_make_perturbed_masks.py
CONDS="gt_erode3 gt_dilate3 gt_erode7 gt_dilate7 gt_erode15 gt_dilate15"
for c in $CONDS; do
  echo "=== $c"
  python 05_run_all_da3.py --device cuda --mask-dir "../masks/$c" --skip-f
done
python 10_mask_study.py $CONDS
echo "done: results/mask_study/"
