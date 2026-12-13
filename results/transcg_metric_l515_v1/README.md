# Corrected L515 pilot

Published December 7, 2026 after review. This supplement supersedes the historical TransCG L515 physical-unit comparisons. The full report draft still needs editorial integration of these corrected findings.

The main correction is that released L515 sensor and reference PNGs are decoded by 4000 into metres. The historical L515 centimetre-labelled findings cannot be used as the corrected results. The models, solver, 76-frame selection, masks and DA3 priors were held fixed.

## Main result

The primary AnchorD comparison, predicted radius-3 G minus F, is -0.197 [-0.426, +0.016] cm. Its interval includes zero. The masked method has a slightly smaller average error in this run, but the scene-based interval does not establish a clear improvement.

The global grounding comparison gives stronger evidence: excluding masked sensor readings from output and fitting reduces error. Output replacement accounts for most of the observed mean change. The additional fit-exclusion change alone is inconclusive for the frozen radius-3 masks.

| Grounding method | Mask/variant | Mean glass MAE (cm) |
|---|---|---:|
| Global | C, no exclusion | 5.155 |
| Global | C2, predicted radius-3 output exclusion only | 3.939 |
| Global | D, predicted radius-3 fit and output exclusion | 3.817 |
| AnchorD | F, no mask | 3.660 |
| AnchorD | G, predicted radius-3 mask (primary) | 3.462 |
| AnchorD | G, predicted radius-0 mask (secondary) | 3.419 |
| AnchorD | G, reference mask (secondary) | 3.919 |

Means are per-frame, seed-averaged where applicable. All listed variants scored 100% of the same released reference-glass support.

![Paired comparisons with uncertainty](corrected_l515_comparisons.png)

## Paired comparisons

| Comparison | Mean difference and 95% interval (cm) | Interpretation |
|---|---|---|
| AnchorD predicted radius-3 G minus F | -0.197 [-0.426, +0.016] | Primary; no clear difference |
| AnchorD predicted radius-0 G minus F | -0.241 [-0.462, -0.044] | Secondary; modest lower error |
| AnchorD reference-mask G minus F | +0.259 [-0.399, +1.055] | Secondary; no clear difference |
| AnchorD radius-0 G minus radius-3 G | -0.044 [-0.104, +0.020] | No clear difference between mask variants |
| Global C2 minus C, predicted radius 3 | -1.216 [-1.694, -0.778] | Output replacement improves accuracy |
| Global D minus C2, predicted radius 3 | -0.122 [-0.276, +0.007] | Extra fit exclusion is inconclusive |
| Global D minus C, predicted radius 3 | -1.338 [-1.903, -0.827] | Combined improvement |

Negative differences favor the first method. The primary setting stays fixed. A secondary radius-0 result does not establish that it beats radius 3: their direct interval includes zero. No settings were changed after these results. These comparisons are exploratory development-scene results and secondary contrasts are not multiplicity-adjusted.

## Verification and limits

- Exact coverage: 76 L515 frames from 13 original development scenes, five seeds, four conditions, 1,520 calls. No D435 or 39-new-scene depth runs were included.
- Local review verified the frozen input-file/prior/mask fingerprints, canonical source and protocol hashes, actual recorded environment and solver identity, all 380 declared frame/seed random keys, and complete deterministic results (1,596 rows).
- Independently recalculated all 4,180 paired frame/seed differences and all reported scene-bootstrap intervals. The Markdown result tables regenerate from the recorded sources and data.
- Lab review records pixel rescoring of all 1,520 full saved output maps and 100 empty-mask controls across both predicted mask variants. All 100 controls report zero pixel/MAE/initialization differences. Metadata input equality and scalar control differences reproduce locally.
- The full depth arrays remain on the lab. This local review independently checked metadata, arithmetic and statistics, not all 1,520 prediction arrays. Original lab review receipts and hashes are preserved.
- These are development-scene comparisons, including the scenes used to choose mask settings. They are not independent held-out depth accuracy results. Intervals resample whole scenes after averaging five seeds within each frame.
- Reference masks include the released attached fixtures. Their optical transparency remains unresolved. No reference masks were edited.
- ClearGrasp and D435 are not rerun or pooled here. No conclusion about those results is newly certified by this L515 run.

## Standalone prior checks

The full, sensor-aligned DA3 prior without sensor-output fusion has mean glass MAE 3.232 cm when fitted to all valid sensor pixels, and 3.152 cm when reference-mask sensor pixels are excluded from the fit. Both have 100% scored glass coverage. These use reference masks where stated, not predicted masks.

The reference-fitted affine diagnostic has MAE 1.417 cm and mean Spearman rank correlation 0.9189. Its scale/offset is fitted to scoring truth, so it is not deployable test accuracy. The mean-reference constant diagnostic is 4.742 cm.

## Evidence

- [Original lab analysis](ANALYSIS.md)
- [Independent local review and comparison statistics](local_review.json)
- [Original lab saved-array review receipt](review.json)
- [Original empty-mask controls](empty_controls.json)
- [Original recorded source and run identity](identity.json)
- [Original per-call ledger](rows.jsonl)

Metadata archive SHA-256: `98ed5852eacac3720efd1b0074f36d607ae710c89fad0d3ce6f64325706490da`.

The raw lab evidence and local review receipt retain their original bytes, including status fields from when they were collected. Current publication status is described here.


## Reproduce the published analysis

From this branch, use an environment with NumPy, pandas, SciPy, OpenCV and CPU JAX:

```bash
python code/43_verify_transcg_metric_results.py
```

This verifies exact coverage, sources and run identity, original input/mask/cache fingerprints, declared random keys, empty-control metadata, all paired differences, scene-bootstrap intervals and numerical report tables. It does not require the raw dataset, model weights or a GPU. The full prediction arrays are not part of this repository, so this is metadata/statistical verification rather than an independent replay of all pixel checks. The verifier accepts an optional `--out` for a new receipt and otherwise writes no files.

To rescore the actual full arrays, use `code/42_analyze_transcg_metric_pilot.py --run` with the original complete lab output directory. To repeat inference, see [the launch guide](../../docs/running/CORRECTED_DEPTH.md) and [frozen pre-run protocol](https://github.com/Mehtab-Cheema26/CSC478-Transparent-Depth/blob/e2be214e312885d5d0e3cefac657164cba0f17db/controls/transcg_metric_pilot_v1/PROTOCOL.md). Keep new live output directories separate from these published metadata files.

## Evidence layout and retention

- This directory contains the 11 original lab metadata/analysis files, the independent local review receipt, and the comparison figure.
- [Source bundle](source_bundle/transfer_manifest.json) records the original private-transfer file hashes; `source_bundle/files/` preserves all ten exact pre-run files. It documents the original wrapper and preparation guide without rewriting experiment history.
- [Corrected smoke metadata](../transcg_metric_smoke_v1/report.json) preserves the passing 72-call control report and metadata for the reference, reversed and resumed passes. Its full arrays are not included.
- Full corrected pilot arrays remain under `/student/cheem133/CSC478-Metric-Pilot/results/transcg_metric_pilot_v1/l515_pilot_v1` on the lab account. They are required for a new pixel-level review; retain them until submission and backup decisions are complete.
- The original metadata handoff SHA-256 is recorded above. The original lab archive did not include the full arrays.

## Suggested teammate update

The corrected L515 pilot is complete and reviewed: 76 original frames, five seeds, four conditions, 1,520 calls. Sensor and reference PNGs now use the released divisor of 4,000, with the same masks, DA3 priors, AnchorD source and solver settings.

The primary AnchorD radius-3 G minus F comparison is -0.197 cm, 95% scene-bootstrap interval [-0.426, +0.016]. Mean errors are F 3.660 cm and G 3.462 cm. This is inconclusive, so the previous L515 gain claim must be replaced. Reference-mask G minus F is also inconclusive. Radius-0 G is a secondary result; it does not clearly beat radius 3 in the direct comparison, so mask settings stay fixed.

Global grounding improves from C 5.155 to D 3.817 cm with the radius-3 masks: -1.338 cm [-1.903, -0.827]. Output replacement alone reaches C2 3.939 cm; the additional fit-exclusion change is inconclusive. Lab pixel checks and all 100 empty-mask controls passed; the metadata/statistical review reproduces locally. Full maps remain on the lab. D435, ClearGrasp and depth on the 39 additional scenes were not rerun here.

Please use this supplement for the corrected L515 report findings. The full report draft and Word/PDF exports still need editorial integration; the Depth Pro comparison and remaining submission checks should be coordinated separately.
