# Mask-Aware Metric Depth Grounding for Transparent Objects

CSC 478 project: test whether excluding transparent-object sensor measurements improves training-free metric grounding of Depth Anything 3 Mono. Grounding DINO and SAM 2.1 predict the exclusion mask; global alignment and AnchorD supply the depth comparisons. Models remain pretrained and frozen.

## Current status - December 12, 2026

The declared development experiments are complete: frozen masks and diagnostics,
corrected TransCG comparisons, ClearGrasp, standalone prior checks, corrected
timing and the simple-method Depth Pro comparison. The exploratory background
analysis adds several clean RGB examples and complete baseline/coverage tables.

Start with [current findings](REPORT.md), [current LaTeX source](reports/final_report/README.md),
[project status](PROJECT_STATUS.md) and [offline reproduction](REPRODUCING.md).
The corrected LaTeX source is the report to compile for submission. Superseded
report drafts and their export tool have been removed from the current tree;
earlier versions remain available in Git history. Final PDF/layout review and
submission-commit agreement remain open.

The 152-frame TransCG depth pilot is development evidence; additional-scene
evaluation is segmentation only. Background appearance and clutter are
confounded, and no verified transparent-background benchmark is claimed.
Depth Pro is evaluated under the simple methods, not AnchorD. Some supplementary
comparisons have unequal coverage, and ClearGrasp's numerical-control and
frame-bootstrap limitations remain explicit.

## Verified findings

| Experiment | Result | Scope |
|---|---|---|
| Pilot mask comparison | Glass + radius-3 dilation: IoU 43.43%, precision 83.67%, recall 45.64% | 152 frames, 13 development scenes |
| Expanded mask evaluation | IoU 34.58% [28.88, 40.62]; 160/780 empty predictions | 39 scenes excluded from prompt selection |
| Pilot empty-mask trace | All 14 empties had no retained DINO boxes; strongest scores were below 0.30 | Diagnostic rerun, all 16 final masks reproduced |
| Controlled AnchorD, predicted radius-3 G minus F | D435: **+1.438 cm** [0.766, 2.247], worse; corrected L515 is listed separately | Retained controlled D435 run; old L515 records are historical |
| Corrected AnchorD on L515, predicted radius-3 G minus F | -0.197 cm [-0.426, +0.016], inconclusive | 76 development frames, 13 scenes, five seeds; frozen settings |
| Corrected global L515, predicted radius-3 D minus C | -1.338 cm [-1.903, -0.827], improvement | Same 76 development frames; most observed change comes from output replacement |
| ClearGrasp predicted G minus F | D415 test: +0.10 cm [0.07, 0.13]; D435 test: +0.05 [-0.03, 0.15]; D435 validation: +1.09 [0.91, 1.28] | Five seeds, separate folders; frame-bootstrap uncertainty caveat |

Depth values are glass MAE; lower is better. Corrected TransCG intervals resample whole scenes after averaging seeds within frames. Legacy L515 intervals do not establish physical-unit accuracy and are superseded by the corrected supplement. Matching keys do not force equal initialization when the valid-pixel pool changes.

## New supporting results

- [Depth Pro](results/depthpro/README.md): DA3 global D has lower mean error in
  all five groups, with paired intervals above zero for Depth Pro minus DA3.
- [Background analysis](results/background_analysis_v1/README.md): 152 frames,
  14 variants; categories and per-frame records preserved, no causal claim.
- [Corrected timing](results/pipeline_timing_corrected_v1/README.md): global
  0.365 s and AnchorD 17.660 s on the fixed diagnostic sample.
- [Corrected depth/cloud illustrations](results/qualitative_corrected_v1/README.md).

## What to read

| File | Purpose |
|---|---|
| [REPORT.md](REPORT.md) | Current methods, controlled results, limitations and sources |
| [PROJECT_STATUS.md](PROJECT_STATUS.md) | Every proposal commitment and its supporting or missing evidence |
| [REPRODUCING.md](REPRODUCING.md) | CPU verification, analysis reproduction and coordinated lab work |
| [ANCHORD_CONTROLS.md](ANCHORD_CONTROLS.md) | Random-state controls, GPU checks and repeated-seed results |
| [EXPANDED_MASK_RESULTS.md](EXPANDED_MASK_RESULTS.md) | Separate 39-new-scene and all-52 mask results |
| [MASK_RESULTS.md](MASK_RESULTS.md) | Original three-prompt, two-dilation pilot |
| [MASK_DIAGNOSTICS.md](MASK_DIAGNOSTICS.md) | Detector/SAM traces, scores, overlays and audit |
| [PILOT_MASK_CONTROLS.md](PILOT_MASK_CONTROLS.md) | Frozen mask interface and pilot verification |

## Repository layout

- `code/`: inference, alignment, acquisition, analysis, verification and offline tests.
- `manifest.json`: original 152-frame comparison set; preserve it.
- `manifests/`: separate frozen 1,036-frame expansion and its protocol.
- `masks/`: 912 pilot predictions across six conditions, 1,036 expansion predictions and 286 ClearGrasp predictions. The 1,948 TransCG artifacts include repeated input frames across settings.
- `results/anchord_pilot_v1/`: current controlled F/G records, identities, provenance and paired analysis.
- `results/lab_predicted/`: received predicted-mask Aâ€“E results; their uncontrolled G values are historical.
- `results/lab/`: original oracle and mask-edge experiments. Uncontrolled F/G conclusions are historical, not current evidence.
- `results/mask_diagnostics/`: reviewed pilot traces and images.
- `controls/`: mask preservation records, experiment protocol and passing GPU control reports.
- `reports/final_report/`: current LaTeX report and its included figures.
- `reports/figures/expanded_52/`: illustrations used by the expanded-mask findings.

## Quick local verification

Use Python with NumPy, pandas, SciPy, OpenCV and CPU JAX. No model weights, raw dataset or GPU are needed for saved-artifact checks:

```bash
python code/23_verify_project.py
python code/43_verify_transcg_metric_results.py
python code/test_stats.py
python code/test_anchord_control.py
python code/test_anchord_analysis.py
```

The first command verifies the completed core artifacts; it does not declare the unperformed proposal experiments complete. [REPRODUCING.md](REPRODUCING.md) lists the remaining offline suites and exact analysis reproduction commands.

## Lab work and data

Raw TransCG images, DA3 caches, model weights and environments remain machine-local. [DATASET_ACQUISITION.md](DATASET_ACQUISITION.md) describes selective acquisition of the original pilot; [EXPANSION_PLAN.md](EXPANSION_PLAN.md) describes the separate expansion. Reuse verified downloads and the working environment. Coordinate the GPU before any new inference.

Use `code/19_anchord_controlled.py` for current F/G experiments. The older `05_run_all_da3.py`, `run_lab.sh` and `run_mask_study.sh` do not control AnchorD's key. Their Aâ€“E outputs remain useful; their F/G values must not be presented as controlled masking effects. Borrowing F with `--skip-f` does not repair that problem.

Depth evaluation on the 39 new scenes remains on hold. ClearGrasp and qualitative export require separate fixed inputs and output directories; do not replace the pilot manifest or tune the frozen masks using new scenes.

## Original work split

Person A implemented and evaluated the text-guided mask pipeline, selective acquisition, expansion, mask diagnostics and illustrated mask reporting. Person B owns the alignment/AnchorD harness, controlled depth experiments and depth analysis. Shared work is the combined report and interpretation. The completed core addresses the original Week 3 split; the proposal checklist also retains the later cross-dataset and qualitative commitments.
