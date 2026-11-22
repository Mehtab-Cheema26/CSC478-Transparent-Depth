# Mask-Aware Metric Depth Grounding for Transparent Objects (CSC 478)

Training-free test of whether ignoring sensor depth inside a transparent-object mask improves monocular depth grounding (Depth Anything 3 Mono + AnchorD) on TransCG.

## Layout
- `code/`: pipeline, alignment methods (A, B, C, C2, D, E0, E), batch runner, breakdowns, figure scripts
- `results/lab/`: full run (152 frames, methods A-G, oracle masks, DA3 Mono): `all_oracle.csv`, breakdown tables, chart
- `results/figures/`: figures used in the project document
- `manifest.json`: the 152-frame subset (TransCG test split, scenes 41, 42, 45, 47-49, 91, 94-99)
- `REPORT.md`: illustrated write-up of the method and results so far
- `LAB_RUNBOOK.md`: setup, execution and result checks for the lab GPU batch

## Not in the repo (download / install separately)
- TransCG dataset (place scenes under `transcg-data-5/transcg`, `transcg-data-10/transcg`, metadata under `transcg-info/transcg`)
- `third_party/`: clone [AnchorD](https://github.com/robot-learning-freiburg/AnchorD) (GPLv3) and [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3), and use Python 3.12 with JAX 0.7.1

## Run
```
cd code
python 01_make_manifest.py 6
python 05_run_all_da3.py --device cuda --out all_oracle   # A-G with DA3 + oracle masks
python 04_breakdowns.py ../results/all_oracle.csv
```
Status: Weeks 1-2 done (oracle masks). Next: Grounding DINO + SAM 2 masks, mask-quality study, bootstrap intervals.
