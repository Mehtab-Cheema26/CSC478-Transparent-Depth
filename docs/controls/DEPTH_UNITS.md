# TransCG depth-unit audit and completed L515 correction

**December 7 resolution for the declared L515 pilot:** corrected inference, deterministic/prior recomputation and review are complete. See the [published corrected results](../../results/transcg_metric_l515_v1/README.md) and [launch/reproduction guide](../running/CORRECTED_DEPTH.md). The original observations and workflow below are preserved as the December 6 audit record. This resolution does not relabel old values, rerun D435 or certify the legacy timing benchmark.

Confirmed December 6, 2026 while preparing calibrated qualitative exports. This issue was not detected by the earlier saved-record integrity and arithmetic checks.

## Confirmed mismatch

The official TransCG loader converts camera 1 (D435) PNG values to metres using a divisor of **1,000**, and camera 2 (L515) using **4,000**. It applies the camera-specific conversion to both sensor and reference depth. Our historical `code/common.py` divides both cameras by 1,000; the timing reader in `code/31_time_pipeline.py` does the same.

Official source revision: `135f9e0ad20592cb40b288c152aff5eda033a765`. See [camera assignment and input loading](https://github.com/Galaxies99/TransCG/blob/135f9e0ad20592cb40b288c152aff5eda033a765/datasets/transcg.py), [conversion and application to reference depth](https://github.com/Galaxies99/TransCG/blob/135f9e0ad20592cb40b288c152aff5eda033a765/utils/data_preparation.py), and the [dataset calibration-file layout](https://graspnet.net/transcg).

Four released PNGs from scene 41, viewpoint 216 were independently inspected using selective ZIP byte ranges. Their SHA-256 values exactly match the controlled pilot's original input inventory. The data has not already been converted to millimetres in our subset.

| File | Positive-pixel median, raw | Historical conversion | Official conversion |
|---|---:|---:|---:|
| D435 sensor, depth1.png | 459 | 0.459 m | 0.459 m |
| D435 reference, depth1-gt.png | 458 | 0.458 m | 0.458 m |
| L515 sensor, depth2.png | 2,331 | 2.331, incorrectly labelled m | 0.58275 m |
| L515 reference, depth2-gt.png | 2,320 | 2.320, incorrectly labelled m | 0.580 m |

The selected members came from the same pinned mirror archive used during acquisition. Archive sizes match the measured release sizes; ZIP CRCs were checked while reading. Full member URLs, SHA-256 values and percentiles are preserved in [release_inspection.json](../../calibration/transcg/release_inspection.json). The four raw sample PNGs remain local audit files and are not added to Git.

## Consequences

- Historical TransCG L515 sensor/reference arrays are four times their correct metric values. Their centimetre-labelled errors and physical comparisons are not validated metric results.
- A scalar change to the published MAEs is not a sufficient correction of the method evaluation. The input scale also affected validity thresholds, Huber residual thresholds and AnchorD optimization. Unit-corrected runs are required before making the earlier L515 accuracy or masking-benefit claims.
- The standalone prior's L515 metric calibration scores and the full-pipeline timings used the legacy conversion too. Prior-file hash matches still establish prediction continuity, not correct physical units. Dimensionless rank diagnostics are distinct from those invalidated metric labels.
- The D435 conversion agrees with the official loader. Segmentation scores do not depend on this conversion. ClearGrasp uses a separate EXR loader and this PNG-conversion issue does not apply to those records.
- DA3 priors depend on RGB rather than these sensor units, so the verified prior cache can be reused. Preserve masks, manifests, original ledgers and model settings.

## Recorded correction workflow

1. Retain the historical loader and records unchanged, with this warning. Do not overwrite old results or silently relabel a rerun.
2. Use the separately added `transcg_metric.py` conversion and validate known encoded distances and camera-specific loading. Record its source and the correction protocol in any new run identity.
3. Recompute deterministic global and standalone assessments in separately named outputs. Compare D435 against the old implementation to check that its conversion is unchanged.
4. Before a repeated-seed AnchorD rerun, exercise the fixed smoke/control cases with corrected inputs, saved arrays and explicit GPU tolerances. The current account requires loading PyTorch before initializing JAX. Do not claim that its existing timing environment certifies historical pixel determinism.
5. Re-evaluate the L515 primary and reference-mask comparisons using the frozen frames/seeds/settings, with unit-corrected sensor/reference input arrays and declared physical thresholds. Agree scope and GPU allocation with the teammate before a long run. No new prompt selection or additional-scene depth expansion is needed.
6. Replace provisional report claims only after reviewing the new run identities and results. Depth Pro comparisons and calibrated point clouds must use the verified metric loader too.

At the time of the December 6 audit, the report and README marked the affected findings provisional. The completed corrected pilot now supersedes those physical-depth claims. A saved-artifact verifier establishes integrity and arithmetic for its specified records; the corrected inference and analysis, rather than relabeling the old scores, resolve the input-unit error.

## Camera calibration

The two released 3 by 3 intrinsic matrices were retrieved separately from `transcg-info.zip`, retaining source attribution and hashes in [calibration/transcg/README.md](../../calibration/transcg/README.md). They were not part of the earlier image-only subset. No calibration values were guessed. Point clouds should use the appropriate camera matrix, full-resolution pixel coordinates and correctly converted depths in metres; corrected controlled depth exports and calibrated illustrations are now available in [the qualitative results](../../results/qualitative_corrected_v1/README.md).
