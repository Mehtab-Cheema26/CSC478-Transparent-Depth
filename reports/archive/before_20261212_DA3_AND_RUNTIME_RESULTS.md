# Standalone DA3 diagnostics and full-pipeline timing

**December 6 correction notice:** the [unit audit](TRANSCG_DEPTH_UNITS_AUDIT.md) confirmed L515 sensor/reference decoding used `/1000` instead of `/4000`. The L515 centimetre-labelled scores below are historical, not validated physical errors. Recompute them with corrected units. Timings also measure legacy preprocessing. Prior-cache continuity remains valid, but does not establish correct sensor units. Rescaling final errors alone is insufficient because calibration/optimization also depend on the input scale.

Completed December 5, 2026 on dh2020pc07, NVIDIA GeForce RTX 4080. This completes the two supplementary checks assigned alongside the [ClearGrasp mask evaluation](CLEARGRASP_MASK_RESULTS.md). The new results use TransCG, not ClearGrasp.

## Input continuity

The user's verified TransCG data was already available, but the original prediction cache was not present in their lab account. We generated a separately recorded cache with the frozen 152-frame manifest, the recorded DA3 source and an immutable Mono Large checkpoint. No model was trained or tuned.

**All 152 newly generated prediction-file SHA-256 values match the historical cache hashes.** Sensor/reference/mask inputs also match the controlled pilot records. The standalone oracle-excluded glass MAEs additionally reproduce historical global method D on all 152 frames: largest absolute difference 9.92e-16 metres, below the declared 1e-10-metre consistency tolerance. This establishes prior continuity and a metric-level calibration check, not a rerun of historical AnchorD F/G depth arrays.

Source: DA3 commit `10c00f31ea73211019a3095226d60627922bb9d9`; checkpoint `depth-anything/DA3MONO-LARGE` at `f465978e618db8cc79c83b8bbf24964857db1875`. Actual checkpoint/config hashes, software versions and input identities are archived. The pre-run availability amendment is [final_checks_fresh_v1](controls/final_checks_fresh_v1/PROTOCOL.md); the original-cache protocol remains unchanged.

## Standalone prior assessment

All 152 development frames, 76 per camera, scored on the released reference glass region with valid reference depth. No sensor readings are copied into these outputs. Sensor-aligned predictions are the DA3 prior transformed by the existing global depth-space affine fitter. Coverage of the scored region is 100% for both sensor-aligned variants.

| Assessment | D435 glass MAE (cm) | L515 glass MAE (cm) |
|---|---:|---:|
| Prior aligned using all valid sensor readings | 2.02 | 13.29 |
| Prior aligned using sensor readings outside the reference mask | 2.70 | 11.99 |
| Reference-fitted affine diagnostic | 1.46 | 5.67 |
| Constant mean-reference-depth diagnostic | 3.34 | 18.97 |

The first two rows use sensor depth to fit scale and offset; the second additionally uses an oracle reference mask for selection. The final two rows use the scoring reference depths themselves to fit their predictions. They are optimistic geometry diagnostics and **must not be presented as deployable depth accuracy**.

Mean within-frame Spearman correlations between unaligned DA3 values and reference glass depth are **0.8485 (D435)** and **0.9189 (L515)**. All 152 correlations are defined, with no negative fitted scales. The raw prior carries useful depth-order information in this development set; it is not sufficient to treat its values as metres or guarantee correct local surfaces and boundaries.

Excluding reference glass readings from this global calibration improves L515 prior MAE but worsens D435 prior MAE. This is consistent with camera-dependent alignment effects. It does not establish the cause of the earlier predicted-mask AnchorD benefit, and it does not replace the controlled F/G comparisons. Background reference depth is not independently assessed.

## Full-pipeline timing

The original four smoke frames include both cameras and known empty/nonempty mask cases: 98/0/D435, 94/90/L515 and 41/216 for both cameras. After one nonempty warmup, each variant processes all four frames three times, giving 12 timed calls per variant. Each timed frame reads RGB/sensor depth, predicts a fresh frozen DINO/SAM mask, runs fresh DA3 inference and applies the selected grounding method. No mask or DA3 prediction cache shortcuts are used in the timed stages.

| Grounding variant | Mean per-frame pipeline (s) | Range (s) | Startup (s) | Warmup (s) |
|---|---:|---:|---:|---:|
| Global D | 0.366 | 0.324 to 0.400 | 16.781 | 0.886 |
| AnchorD G | 16.379 | 10.331 to 22.464 | 21.126 | 69.862 |

| Mean stage time (s) | Global D | AnchorD G |
|---|---:|---:|
| Input reading | 0.030 | 0.030 |
| DINO/SAM and dilation | 0.163 | 0.153 |
| DA3 inference and resize | 0.149 | 0.147 |
| Grounding | 0.024 | 16.049 |

AnchorD optimization dominates its pipeline time on these cases. The long initial warmup is reported separately from steady-state frame processing. Both variants' regenerated masks match the preserved pilot masks with zero changed pixels across the measured calls.

CUDA is synchronized around timed work, and AnchorD output is materialized before stopping its timer. Startup includes script initialization and cached model loading; it excludes interpreter launch and network cold downloads. Per-frame measurements exclude scoring, reference-depth loading and disk output. The four deliberately selected diagnostic frames are not a representative runtime benchmark, and timing does not show which method is more accurate.

The new environment uses Python 3.12.16, torch 2.8.0+cu126, transformers 4.57.1, NumPy 1.26.4, OpenCV 4.11, SciPy 1.17.1 and JAX/jaxlib 0.7.1. The original deterministic XLA flags and seed 0 are used for AnchorD timing. This does not independently certify historical F/G numerical determinism on a different driver.

## Evidence and review

- [Standalone report](results/standalone_da3_fresh_v1/REPORT.md), [per-frame CSV](results/standalone_da3_fresh_v1/per_frame.csv), [summary](results/standalone_da3_fresh_v1/summary.json) and [identity](results/standalone_da3_fresh_v1/identity.json).
- [Fresh-cache identity](results/standalone_da3_fresh_v1/cache_identity.json) and [all 152 cache receipts](results/standalone_da3_fresh_v1/cache_receipt.json).
- [Global pipeline report](results/pipeline_timing_v1/global/REPORT.md) and [AnchorD pipeline report](results/pipeline_timing_v1/anchord/REPORT.md), with raw timing CSVs, summaries, identities and script elapsed times alongside them.
- [Local review](results/final_checks_review/review.json) and [historical D consistency check](results/final_checks_review/historical_d_check.json).

The transferred package checksum is `3db2370905c73dedf5e0f13354bc626fdacaefa38c32c7b927e101f0e941c0d9`. Local review verified this checksum, input/cache/source/checkpoint provenance, all analysis/timing row counts, numerical consistency and aggregate arithmetic. Raw fresh priors and input images were not transferred in this package, so local review did not rerun inference or independently rescore pixels. Original lab artifact bytes are preserved.

The raw fresh priors remain at `$HOME/CSC478-Depth-Checks/cache/da3_standalone_fresh_v1/DA3MONO-LARGE/`. Existing TransCG masks/results and the manifest were not overwritten, and no depth runs on the 39 expanded scenes were started.

The three assigned Person A tasks have saved evidence: ClearGrasp masks, pipeline timing and standalone prior diagnostics. Update December 6: the teammate's [ClearGrasp depth results](results/cleargrasp_results/README.md) are also published and reviewed. They do not show a mean AnchorD benefit from masking in the three evaluated folders. Other proposal/report deliverables remain tracked in [PROJECT_STATUS.md](PROJECT_STATUS.md).
