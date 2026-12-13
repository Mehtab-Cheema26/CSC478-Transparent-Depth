# Mask-Aware Metric Depth Grounding for Transparent Objects

CSC 478 project: test whether excluding transparent-object sensor measurements
improves metric depth grounding without task-specific network training.
Grounding DINO and SAM 2.1 produce masks, DA3 Mono supplies a depth prior,
and global alignment or AnchorD grounds it using sensor measurements.

Start with [the findings](docs/FINDINGS.md) and [reproduction instructions](REPRODUCING.md).
The completed experiments include the TransCG development pilot, frozen mask
expansion, corrected L515 analysis, ClearGrasp, Depth Pro under the simple
methods, standalone DA3 diagnostics, corrected timing and exploratory background
analysis. The final paper is maintained and submitted separately; no report
LaTeX or bibliography is included in this code submission.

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

## Documentation

| Guide | Purpose |
|---|---|
| [Findings](docs/FINDINGS.md) | Current conclusions, limitations and evidence links |
| [Pilot masks](docs/masks/PILOT.md) | Prompt/dilation comparison and preservation controls |
| [52-scene expansion](docs/masks/EXPANSION.md) | Frozen selection, new-scene results and reproduction |
| [ClearGrasp masks](docs/masks/CLEARGRASP.md) | Split results, input naming and generation commands |
| [Mask diagnostics](docs/masks/DIAGNOSTICS.md) | Empty predictions and partial-mask evidence |
| [Reference-mask fixtures](docs/masks/MARKERS.md) | Marker attachments and annotation limits |
| [AnchorD controls](docs/controls/ANCHORD.md) | Random-state controls and historical experiment context |
| [Depth-unit correction](docs/controls/DEPTH_UNITS.md) | D435/L515 decoding and correction rationale |
| [Data acquisition](docs/running/DATA.md) | Selective acquisition of the fixed TransCG pilot |
| [Corrected depth experiments](docs/running/CORRECTED_DEPTH.md) | Completed smoke gate and L515 pilot reproduction |
| [Timing reproduction](docs/running/TIMING.md) | Corrected full-pipeline timing and offline verification |
| [DA3 and runtime results](docs/results/DA3_RUNTIME.md) | Standalone prior diagnostics and corrected timing |

## Repository layout

- `code/`: acquisition, inference, grounding, analysis, verification and tests.
- `manifest.json`, `cleargrasp_manifest.json`, `manifests/`: frozen frame selections.
- `masks/`: 912 pilot PNGs, 1,036 expansion PNGs and 286 ClearGrasp PNGs, with metadata.
- `results/`: result ledgers, numerical summaries, diagnostic images and provenance.
- `controls/`: recorded protocols, preservation fingerprints and numerical controls.
- `calibration/`: released camera intrinsics and their provenance.
- `docs/`: study explanations and reproduction guides grouped by topic.
- `reports/`: scientific figures and their guide, without report source.
- `requirements-lab.txt`, `setup_lab.sh`: pinned lab setup entry points.

Raw datasets, model weights, environments and full lab depth arrays are excluded
from Git. Reuse verified data and coordinate GPU use before new inference.

## Verification and interpretation

[REPRODUCING.md](REPRODUCING.md) lists the current offline checks, dependencies
and exact limits. The TransCG depth results are development evidence from 13
scenes; the additional 39 scenes assess segmentation only. Background labels
are exploratory and confounded with clutter. ClearGrasp frame-bootstrap and
numerical-control limitations remain disclosed. Depth Pro was tested with
the simple methods, not AnchorD.

Historical result records and hashed protocols retain their original bytes.
Old L515 depth labels and uncontrolled AnchorD comparisons are superseded by
the corrected findings. Follow the current guides rather than replaying an
old runbook. Historical protocol links can be read in their recorded Git
commit context without altering the evidence.

## Final submission

Review the separately maintained report PDF, figures, citations and required
format, then have both authors confirm the submission commit. The repository
contains the code and evidence; the final report is submitted separately.
