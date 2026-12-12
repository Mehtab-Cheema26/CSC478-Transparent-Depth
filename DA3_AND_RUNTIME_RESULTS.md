# Standalone DA3 diagnostics and corrected pipeline timing

Current L515 depth is decoded using /4000; D435 uses /1000. Both sensor and
reference conversion precede filtering, alignment and optimization. Old final
errors must not be repaired by dividing them by four.

All 152 regenerated DA3 prediction-file hashes match the historical priors.
This establishes input continuity, not correct geometry or deployable accuracy.

| Standalone assessment, no sensor-output fusion | D435 MAE (cm) | L515 MAE (cm) |
|---|---:|---:|
| Prior aligned to all valid sensor readings | 2.022 | 3.232 |
| Prior aligned outside reference mask | 2.703 | 3.152 |
| Reference-fitted affine diagnostic | 1.464 | 1.417 |
| Constant mean-reference diagnostic | 3.338 | 4.742 |

The final two rows use scoring truth to fit the estimate and are optimistic
diagnostics, not deployable test accuracy. Spearman means are 0.8485 (D435)
and 0.9189 (L515). See the corrected L515 standalone records in
[the reviewed pilot](results/transcg_metric_l515_v1/README.md).

| Corrected pipeline, RTX 4080 | Mean (s) | Range (s) | Startup (s) | Warmup (s) |
|---|---:|---:|---:|---:|
| Global D | 0.365 | 0.323--0.399 | 18.946 | 0.861 |
| AnchorD G | 17.660 | 10.205--21.524 | 17.664 | 68.889 |

Four fixed frames, three measured repetitions per grounder, 24 measured calls
and two separate warmups. Fresh DINO/SAM masks and DA3 inference are timed,
not cached predictions. CUDA/JAX synchronization is explicit. Two cases skip
SAM after empty detections. This is diagnostic, not representative throughput.
Mean grounding stages are 0.018 s (global) and 17.327 s (AnchorD).

Run `python code/47_verify_corrected_timing.py` for the saved-row/source check,
which preserves receipts and performs no inference. See
[timing records](results/pipeline_timing_corrected_v1/README.md) and
[new-run instructions](METRIC_TIMING_RUN.md).
The exact previous guide is preserved in
[the archive](reports/archive/before_20261212_DA3_AND_RUNTIME_RESULTS.md).
