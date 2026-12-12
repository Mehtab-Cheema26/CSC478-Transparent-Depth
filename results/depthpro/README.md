# Depth Pro against DA3 Mono

Glass MAE in cm, same frames, masks, fitting code and scoring for both models. Depth Pro (`apple/DepthPro-hf`, Hugging Face
`transformers`, revision `de816c8c`) predicts metres and estimates its own focal length. No intrinsics are given, no setting was
tuned, and the model runs once per frame on the unmodified RGB image. TransCG depth uses the corrected camera-specific units.
Made by `code/44_depthpro.py` (predictions and scoring, RTX 4080) and `code/45_analyze_depthpro.py` (this page).
Mask-aware methods use the frozen radius-3 predicted masks unless stated. ClearGrasp: 286 frames; TransCG: the 152-frame
pilot (76 D435, 76 L515). This is the simple-method comparison only. AnchorD was not run with Depth Pro.

## Mean glass MAE (cm), predicted masks

| Group | Frames | C DA3 | C DepthPro | D DA3 | D DepthPro | E DA3 | E DepthPro | prior_aligned DA3 | prior_aligned DepthPro |
|---|---|---|---|---|---|---|---|---|---|
| ClearGrasp D415 test | 90 | 1.71 | 2.08 | 1.37 | 1.75 | 1.46 | 2.07 | 1.29 | 1.72 |
| ClearGrasp D435 test | 23 | 1.75 | 2.67 | 1.47 | 3.37 | 1.74 | 2.76 | 1.16 | 3.63 |
| ClearGrasp D435 val | 173 | 2.80 | 3.43 | 1.90 | 3.93 | 2.12 | 3.20 | 1.76 | 3.85 |
| TransCG D435 | 76 | 1.04 | 1.31 | 1.67 | 2.38 | 1.62 | 1.93 | 2.37 | 3.24 |
| TransCG L515 | 76 | 5.15 | 5.18 | 3.82 | 4.21 | 3.94 | 4.06 | 3.08 | 4.07 |

C uses all sensor pixels to fit, D leaves the masked pixels out of the fit and the output, E is the patch-wise version,
"prior_aligned" is the model fitted to the sensor and used everywhere without copying any sensor value.

## Without any grounding

| Group | Raw sensor (where it reads) | Depth Pro alone |
|---|---|---|
| ClearGrasp D415 test | 2.38 | 28.28 |
| ClearGrasp D435 test | 2.04 | 51.12 |
| ClearGrasp D435 val | 3.61 | 23.14 |
| TransCG D435 | 0.77 | 63.63 |
| TransCG L515 | 5.23 | 25.67 |

Depth Pro's own metres are far from the reference on these close-range scenes. On four ClearGrasp frames checked by hand, its estimated focal lengths were within
about 20% of the camera's, so the focal estimate alone does not explain this. TransCG intrinsics were not checked. The conversion to metres follows the
published model (inverse depth scaled by width over focal length). The raw sensor row is scored only where it gives a reading.

## Depth Pro minus DA3 (negative means Depth Pro is better)

| Group | Method | Difference (cm) | 95% interval | Depth Pro better on |
|---|---|---|---|---|
| ClearGrasp D415 test | prior_aligned | +0.43 | [+0.23, +0.63] | 31% of frames |
| ClearGrasp D415 test | C | +0.37 | [+0.23, +0.51] | 26% of frames |
| ClearGrasp D415 test | D | +0.38 | [+0.19, +0.58] | 32% of frames |
| ClearGrasp D415 test | E | +0.61 | [+0.40, +0.80] | 20% of frames |
| ClearGrasp D435 test | prior_aligned | +2.47 | [+1.61, +3.65] | 4% of frames |
| ClearGrasp D435 test | C | +0.92 | [+0.50, +1.41] | 9% of frames |
| ClearGrasp D435 test | D | +1.89 | [+1.00, +3.11] | 9% of frames |
| ClearGrasp D435 test | E | +1.02 | [+0.65, +1.41] | 4% of frames |
| ClearGrasp D435 val | prior_aligned | +2.09 | [+1.48, +2.75] | 25% of frames |
| ClearGrasp D435 val | C | +0.62 | [+0.44, +0.84] | 20% of frames |
| ClearGrasp D435 val | D | +2.03 | [+1.43, +2.69] | 24% of frames |
| ClearGrasp D435 val | E | +1.08 | [+0.70, +1.52] | 27% of frames |
| TransCG D435 | prior_aligned | +0.87 | [+0.23, +1.63] | 33% of frames |
| TransCG D435 | C | +0.27 | [+0.09, +0.48] | 30% of frames |
| TransCG D435 | D | +0.71 | [+0.21, +1.24] | 32% of frames |
| TransCG D435 | E | +0.31 | [-0.05, +0.65] | 43% of frames |
| TransCG L515 | prior_aligned | +0.98 | [+0.59, +1.36] | 20% of frames |
| TransCG L515 | C | +0.03 | [-0.00, +0.05] | 30% of frames |
| TransCG L515 | D | +0.39 | [+0.16, +0.63] | 22% of frames |
| TransCG L515 | E | +0.12 | [-0.09, +0.32] | 37% of frames |

## Reference masks

| Group | D, ref. masks, DA3 | D, ref. masks, Depth Pro |
|---|---|---|
| ClearGrasp D415 test | 1.29 | 1.71 |
| ClearGrasp D435 test | 1.17 | 3.61 |
| ClearGrasp D435 val | 1.77 | 3.85 |
| TransCG D435 | 2.70 | 3.63 |
| TransCG L515 | 3.15 | 4.16 |

## Notes

- DA3 results here reproduce the published ones: ClearGrasp method D matches per frame, and corrected L515 C, C2 and D match
  the corrected pilot's means (5.155, 3.939, 3.817 cm).
- Intervals resample TransCG scenes. ClearGrasp has no scene labels, so its intervals resample single frames and are probably
  too narrow. The TransCG frames are the development scenes, including those used to choose the mask settings.
- Predictions are float32 at full image size; the per-frame record of model revision, library versions and file hashes is in
  `cleargrasp.identity.json` and `transcg.identity.json`.
