# ClearGrasp results

Glass MAE in cm on the 286 real ClearGrasp frames (D415 test 90, D435 test 23, D435 val 173), scored on the dataset's glass
mask where the reference depth is valid. AnchorD F and G are averaged over seeds 0-4 within each frame first. Made by
`code/36_analyze_cleargrasp.py`. Device: NVIDIA GeForce RTX 4080, XLA flags `--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0`.

The three AnchorD runs (`f_seeds0-4`, `g_pred_seeds0-4`, `g_oracle_seeds0-4`) share the same code, AnchorD, solver,
package versions, device and raw input files, and each has 1,430/1,430 finite results. G(pred) uses the published
`cleargrasp_glass_dilate3` masks; G(ref) uses ClearGrasp's own glass masks. F keeps the sensor readings; G marks them missing inside the mask.

## Mean MAE (cm)

| Folder | Frames | Raw sensor* | C | D, ref. masks | D, pred. masks | E, pred. masks | F | G, pred. masks | G, ref. masks |
|---|---|---|---|---|---|---|---|---|---|
| D415 test | 90 | 2.38 | 1.71 | 1.29 | 1.37 | 1.46 | 1.30 | 1.40 | 1.40 |
| D435 test | 23 | 2.04 | 1.75 | 1.17 | 1.47 | 1.74 | 1.09 | 1.14 | 1.18 |
| D435 val | 173 | 3.61 | 2.80 | 1.77 | 1.90 | 2.12 | 1.90 | 2.98 | 3.04 |
| D435 all | 196 | 3.42 | 2.68 | 1.70 | 1.85 | 2.07 | 1.80 | 2.77 | 2.82 |
| All | 286 | 3.09 | 2.37 | 1.57 | 1.70 | 1.88 | 1.64 | 2.34 | 2.38 |

\*Raw sensor is scored only where it gives a reading (38% of glass pixels on D415 test, 72% on D435 test, 60% on D435 val),
so it is not comparable with the full-coverage columns. C fits all valid sensor pixels; D and E use the stated mask.

## Does hiding the sensor's glass readings help? (G minus F)

Positive means G is worse than F.

| Folder | Comparison | Mean (cm) | 95% interval | First is better on |
|---|---|---|---|---|
| D415 test | G(pred) - F | +0.10 | [+0.07, +0.13] | 23% of frames |
| D415 test | G(ref) - F | +0.10 | [+0.07, +0.13] | 23% of frames |
| D435 test | G(pred) - F | +0.05 | [-0.03, +0.15] | 48% of frames |
| D435 test | G(ref) - F | +0.09 | [-0.02, +0.21] | 48% of frames |
| D435 val | G(pred) - F | +1.09 | [+0.91, +1.28] | 18% of frames |
| D435 val | G(ref) - F | +1.15 | [+0.97, +1.32] | 17% of frames |
| D435 all | G(pred) - F | +0.97 | [+0.80, +1.14] | 22% of frames |
| D435 all | G(ref) - F | +1.02 | [+0.86, +1.19] | 21% of frames |
| All | G(pred) - F | +0.69 | [+0.57, +0.82] | 22% of frames |
| All | G(ref) - F | +0.73 | [+0.61, +0.86] | 22% of frames |

## Other paired differences

| Folder | Comparison | Mean (cm) | 95% interval | First is better on |
|---|---|---|---|---|
| D415 test | G(pred) - D(pred) | +0.04 | [-0.10, +0.18] | 54% of frames |
| D415 test | D(pred) - F | +0.06 | [-0.06, +0.18] | 40% of frames |
| D415 test | F - C | -0.41 | [-0.54, -0.27] | 79% of frames |
| D435 test | G(pred) - D(pred) | -0.33 | [-0.55, -0.09] | 78% of frames |
| D435 test | D(pred) - F | +0.38 | [+0.15, +0.60] | 17% of frames |
| D435 test | F - C | -0.66 | [-0.86, -0.43] | 91% of frames |
| D435 val | G(pred) - D(pred) | +1.09 | [+0.83, +1.34] | 30% of frames |
| D435 val | D(pred) - F | +0.00 | [-0.14, +0.15] | 50% of frames |
| D435 val | F - C | -0.91 | [-1.11, -0.71] | 80% of frames |
| D435 all | G(pred) - D(pred) | +0.92 | [+0.69, +1.15] | 36% of frames |
| D435 all | D(pred) - F | +0.05 | [-0.08, +0.18] | 46% of frames |
| D435 all | F - C | -0.88 | [-1.06, -0.70] | 81% of frames |
| All | G(pred) - D(pred) | +0.64 | [+0.47, +0.82] | 42% of frames |
| All | D(pred) - F | +0.05 | [-0.04, +0.15] | 44% of frames |
| All | F - C | -0.73 | [-0.86, -0.60] | 80% of frames |

## By glass size (terciles of the glass fraction)

| area | Frames | Mean_glass_fraction | F_cm | G_pred_minus_F_cm | G_ref_minus_F_cm |
|---|---|---|---|---|---|
| small | 96 | 0.016 | 1.257 | 0.163 | 0.183 |
| medium | 95 | 0.038 | 1.715 | 0.633 | 0.640 |
| large | 95 | 0.084 | 1.964 | 1.292 | 1.378 |

By folder, G(ref) - F: real-test/d415 small +0.04 cm (n=27); real-test/d415 medium +0.13 cm (n=31); real-test/d415 large +0.13 cm (n=32); real-test/d435 small +0.07 cm (n=19); real-test/d435 medium +0.19 cm (n=4); real-val/d435 small +0.30 cm (n=50); real-val/d435 medium +0.94 cm (n=60); real-val/d435 large +2.01 cm (n=63).

## By predicted-mask quality (IoU with the dataset mask)

| iou_bin | Frames | G_pred_minus_F_cm |
|---|---|---|
| (-0.01, 0.5] | 61 | 0.19 |
| (0.5, 0.7] | 33 | 0.64 |
| (0.7, 0.85] | 26 | 0.64 |
| (0.85, 1.0] | 166 | 0.90 |

## Checks and notes

- 15 frames have an empty predicted mask (real-test/d435 8, real-val/d435 4, real-test/d415 3). Their sensor inputs are identical for G and F; numerical outputs are not exactly equal.
  The largest seed-averaged MAE difference is 0.0020 cm. On the other 271 frames G(pred) - F is +0.73 cm [+0.60, +0.86].
- Seed range inside a frame (max minus min MAE, averaged over frames): F 0.16 cm, G(pred) 0.10 cm.
- F and G share the random keys, but their initial scale and bias differ because the sensor pixels they sample differ.
- Intervals resample frames independently. The manifest has no scene grouping, so dependence between related images is unmodelled and intervals may be too narrow.
- ClearGrasp here includes D415 and D435, not L515. This does not replicate the TransCG L515 sensor condition or establish how all sensors with unreliable glass readings behave.
- Reference-mask G does not reverse the subgroup pattern, suggesting imperfect predicted masks are not the sole explanation. This does not establish causal equivalence between mask types.
- D(pred) is worse than F on D435 test (+0.38 cm); its D415-test and D435-val intervals include zero. An interval spanning zero does not establish equivalence.
- Glass-area and IoU groups are post-hoc descriptive comparisons with different image/folder composition. Their associations do not establish a causal size or mask-quality effect; secondary intervals are not multiplicity-adjusted.
- GPU control checks: the per-pixel repeat tolerance was missed on one D435 frame (4.9 mm) while control glass MAE moved by at most
  0.00401 cm; see ANCHORD_CONTROLS.md. These control observations are not an upper bound on every full-run numerical difference.
