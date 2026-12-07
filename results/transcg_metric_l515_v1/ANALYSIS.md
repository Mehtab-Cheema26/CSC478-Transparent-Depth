# Corrected-unit L515 pilot

76 original development frames in 13 scenes, five seeds, 1,520 calls. L515 decoded by 4000 into metres.
Primary: radius-3 predicted G minus F. Negative paired differences favor the first method.
Historical L515 centimetre-labelled results are not pooled or rescaled. D435 and new-scene depth are not rerun here.
All saved AnchorD outputs were independently rescored; empty-mask controls passed at the declared tolerances.
Deterministic D comparisons were recomputed on the same corrected inputs. See the support counts and coverage below.
# Controlled AnchorD analysis

76 frames, seeds [0, 1, 2, 3, 4], scale 1.0. Values are glass MAE in cm. Intervals are 95% scene-cluster bootstrap intervals on seed-averaged frame values. Negative differences favor the first method.

## L515

| Condition | Mean MAE | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Median frame SD over seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| F | 3.660 | 3.724 | 3.655 | 3.596 | 3.732 | 3.592 | 0.310 |
| G:gdino_sam2_glass | 3.419 | 3.493 | 3.345 | 3.405 | 3.439 | 3.413 | 0.292 |
| G:gdino_sam2_glass_dilate3 | 3.462 | 3.565 | 3.358 | 3.476 | 3.445 | 3.468 | 0.294 |
| G:oracle | 3.919 | 3.953 | 3.873 | 4.037 | 3.852 | 3.879 | 0.351 |

| Comparison | Mean difference [95% interval] | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Median frame SD over seeds | Scenes favoring first | Frames favoring first |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G:gdino_sam2_glass_dilate3 - F (primary) | -0.197 [-0.426, +0.016] | -0.159 | -0.297 | -0.120 | -0.287 | -0.124 | 0.384 | 7/13 | 43/76 |
| G:gdino_sam2_glass - F | -0.241 [-0.462, -0.044] | -0.232 | -0.310 | -0.192 | -0.293 | -0.179 | 0.368 | 8/13 | 46/76 |
| G:oracle - F | +0.259 [-0.399, +1.055] | +0.229 | +0.219 | +0.441 | +0.120 | +0.287 | 0.568 | 7/13 | 38/76 |
| G:gdino_sam2_glass - G:gdino_sam2_glass_dilate3 | -0.044 [-0.104, +0.020] | -0.072 | -0.013 | -0.072 | -0.006 | -0.055 | 0.391 | 9/13 | 38/76 |
| G:gdino_sam2_glass_dilate3 - G:oracle | -0.456 [-1.097, +0.020] | -0.388 | -0.515 | -0.561 | -0.407 | -0.410 | 0.530 | 7/13 | 46/76 |
| D[gdino_sam2_glass_dilate3] - F | +0.157 [-0.195, +0.516] | +0.093 | +0.163 | +0.221 | +0.085 | +0.225 | 0.310 | 6/13 | 36/76 |
| D[gdino_sam2_glass_dilate3] - G:gdino_sam2_glass_dilate3 | +0.355 [+0.010, +0.736] | +0.252 | +0.459 | +0.341 | +0.372 | +0.349 | 0.294 | 4/13 | 35/76 |
| D[gdino_sam2_glass] - F | +0.172 [-0.178, +0.536] | +0.108 | +0.178 | +0.236 | +0.100 | +0.240 | 0.310 | 6/13 | 36/76 |
| D[gdino_sam2_glass] - G:gdino_sam2_glass | +0.413 [+0.051, +0.813] | +0.340 | +0.488 | +0.428 | +0.394 | +0.419 | 0.292 | 4/13 | 31/76 |
| D[oracle] - F | -0.508 [-0.995, +0.078] | -0.573 | -0.503 | -0.445 | -0.581 | -0.440 | 0.310 | 10/13 | 60/76 |
| D[oracle] - G:oracle | -0.767 [-1.054, -0.469] | -0.801 | -0.722 | -0.886 | -0.701 | -0.727 | 0.351 | 12/13 | 61/76 |

Depth coverage (% of scorable reference glass pixels):

| Condition | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Lowest single frame |
|---|---:|---:|---:|---:|---:|---:|
| F | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| G:gdino_sam2_glass | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| G:gdino_sam2_glass_dilate3 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| G:oracle | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| D[gdino_sam2_glass_dilate3] | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| D[gdino_sam2_glass] | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| D[oracle] | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |

Frames whose scored pixel count differs between conditions or seeds: 0. MAE is computed over finite positive predictions, so on such frames the methods are not scored on identical pixels.

## Corrected deterministic methods

MAE means below use scorable frames, whose count is explicit. Coverage includes every frame.
A method with missing support cannot be called better based only on its conditional MAE.

| Mask | Method | Scorable frames | Mean glass MAE (cm) | Mean coverage |
|---|---|---:|---:|---:|
| gdino_sam2_glass | A | 76/76 | 5.229 | 96.64% |
| gdino_sam2_glass | B | 76/76 | 6.919 | 98.35% |
| gdino_sam2_glass | C | 76/76 | 5.155 | 100.00% |
| gdino_sam2_glass | C2 | 76/76 | 3.951 | 100.00% |
| gdino_sam2_glass | D | 76/76 | 3.832 | 100.00% |
| gdino_sam2_glass | E | 76/76 | 4.048 | 100.00% |
| gdino_sam2_glass | E0 | 76/76 | 4.583 | 100.00% |
| gdino_sam2_glass_dilate3 | A | 76/76 | 5.229 | 96.64% |
| gdino_sam2_glass_dilate3 | B | 76/76 | 6.919 | 98.35% |
| gdino_sam2_glass_dilate3 | C | 76/76 | 5.155 | 100.00% |
| gdino_sam2_glass_dilate3 | C2 | 76/76 | 3.939 | 100.00% |
| gdino_sam2_glass_dilate3 | D | 76/76 | 3.817 | 100.00% |
| gdino_sam2_glass_dilate3 | E | 76/76 | 3.941 | 100.00% |
| gdino_sam2_glass_dilate3 | E0 | 76/76 | 4.588 | 100.00% |
| oracle | A | 76/76 | 5.229 | 96.64% |
| oracle | B | 76/76 | 6.919 | 98.35% |
| oracle | C | 76/76 | 5.155 | 100.00% |
| oracle | C2 | 76/76 | 3.232 | 100.00% |
| oracle | D | 76/76 | 3.152 | 100.00% |
| oracle | E | 76/76 | 3.203 | 100.00% |
| oracle | E0 | 76/76 | 4.318 | 100.00% |

| Mask | Paired comparison | Mean difference (cm), scene-bootstrap 95% interval |
|---|---|---|
| gdino_sam2_glass_dilate3 | C2 minus C | -1.216 [-1.694, -0.778] |
| gdino_sam2_glass_dilate3 | D minus C2 | -0.122 [-0.276, +0.007] |
| gdino_sam2_glass_dilate3 | D minus C | -1.338 [-1.903, -0.827] |
| gdino_sam2_glass | C2 minus C | -1.204 [-1.678, -0.773] |
| gdino_sam2_glass | D minus C2 | -0.119 [-0.263, -0.000] |
| gdino_sam2_glass | D minus C | -1.323 [-1.877, -0.822] |
| oracle | C2 minus C | -1.923 [-2.600, -1.268] |
| oracle | D minus C2 | -0.081 [-0.461, +0.361] |
| oracle | D minus C | -2.003 [-2.929, -1.049] |
