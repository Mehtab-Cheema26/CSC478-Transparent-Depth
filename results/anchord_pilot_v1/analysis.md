# Controlled AnchorD analysis

152 frames, seeds [0, 1, 2, 3, 4], scale 1.0. Values are glass MAE in cm. Intervals are 95% scene-cluster bootstrap intervals on seed-averaged frame values. Negative differences favor the first method.

## D435

| Condition | Mean MAE | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Median frame SD over seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| F | 2.394 | 2.397 | 2.406 | 2.301 | 2.468 | 2.400 | 0.271 |
| G:gdino_sam2_glass | 3.727 | 3.740 | 3.653 | 3.788 | 3.720 | 3.736 | 0.211 |
| G:gdino_sam2_glass_dilate3 | 3.832 | 3.919 | 3.806 | 3.795 | 3.876 | 3.763 | 0.162 |
| G:oracle | 4.948 | 4.978 | 4.960 | 4.906 | 4.990 | 4.908 | 0.208 |

| Comparison | Mean difference [95% interval] | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Median frame SD over seeds | Scenes favoring first | Frames favoring first |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G:gdino_sam2_glass_dilate3 - F (primary) | +1.438 [+0.766, +2.247] | +1.522 | +1.400 | +1.495 | +1.408 | +1.363 | 0.328 | 0/13 | 7/76 |
| G:gdino_sam2_glass - F | +1.333 [+0.677, +2.126] | +1.343 | +1.246 | +1.488 | +1.253 | +1.337 | 0.326 | 0/13 | 9/76 |
| G:oracle - F | +2.554 [+1.762, +3.369] | +2.581 | +2.554 | +2.605 | +2.522 | +2.509 | 0.367 | 0/13 | 3/76 |
| G:gdino_sam2_glass - G:gdino_sam2_glass_dilate3 | -0.104 [-0.166, -0.044] | -0.179 | -0.153 | -0.007 | -0.155 | -0.026 | 0.240 | 12/13 | 51/76 |
| G:gdino_sam2_glass_dilate3 - G:oracle | -1.116 [-1.627, -0.669] | -1.059 | -1.154 | -1.111 | -1.114 | -1.146 | 0.289 | 12/13 | 69/76 |
| D[oracle] - F | +0.308 [-0.109, +0.709] | +0.306 | +0.296 | +0.402 | +0.235 | +0.303 | 0.271 | 6/13 | 32/76 |
| D[oracle] - G:oracle | -2.246 [-2.794, -1.703] | -2.275 | -2.257 | -2.204 | -2.287 | -2.206 | 0.208 | 13/13 | 75/76 |
| D[gdino_sam2_glass_dilate3] - F | -0.720 [-1.133, -0.291] | -0.723 | -0.732 | -0.627 | -0.794 | -0.726 | 0.271 | 11/13 | 59/76 |
| D[gdino_sam2_glass_dilate3] - G:gdino_sam2_glass_dilate3 | -2.158 [-2.767, -1.602] | -2.245 | -2.132 | -2.122 | -2.202 | -2.089 | 0.162 | 13/13 | 75/76 |
| D[gdino_sam2_glass] - F | -0.775 [-1.176, -0.365] | -0.777 | -0.787 | -0.681 | -0.848 | -0.780 | 0.271 | 11/13 | 60/76 |
| D[gdino_sam2_glass] - G:gdino_sam2_glass | -2.108 [-2.712, -1.568] | -2.120 | -2.033 | -2.169 | -2.101 | -2.117 | 0.211 | 13/13 | 75/76 |

Depth coverage (% of scorable reference glass pixels):

| Condition | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Lowest single frame |
|---|---:|---:|---:|---:|---:|---:|
| F | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| G:gdino_sam2_glass | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| G:gdino_sam2_glass_dilate3 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| G:oracle | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| D[oracle] | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| D[gdino_sam2_glass_dilate3] | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| D[gdino_sam2_glass] | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |

Frames whose scored pixel count differs between conditions or seeds: 0. MAE is computed over finite positive predictions, so on such frames the methods are not scored on identical pixels.

## L515

| Condition | Mean MAE | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Median frame SD over seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| F | 15.074 | 15.255 | 14.666 | 15.037 | 15.385 | 15.024 | 1.847 |
| G:gdino_sam2_glass | 13.401 | 13.763 | 13.082 | 13.161 | 13.578 | 13.424 | 1.489 |
| G:gdino_sam2_glass_dilate3 | 13.528 | 13.655 | 13.258 | 13.703 | 13.439 | 13.585 | 1.745 |
| G:oracle | 14.885 | 14.990 | 14.885 | 15.409 | 14.750 | 14.392 | 2.277 |

| Comparison | Mean difference [95% interval] | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Median frame SD over seeds | Scenes favoring first | Frames favoring first |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G:gdino_sam2_glass_dilate3 - F (primary) | -1.546 [-2.498, -0.728] | -1.600 | -1.408 | -1.335 | -1.946 | -1.439 | 2.232 | 10/13 | 46/76 |
| G:gdino_sam2_glass - F | -1.672 [-2.591, -0.823] | -1.493 | -1.584 | -1.877 | -1.807 | -1.600 | 2.229 | 10/13 | 53/76 |
| G:oracle - F | -0.188 [-2.630, +2.683] | -0.265 | +0.219 | +0.371 | -0.635 | -0.632 | 3.150 | 8/13 | 42/76 |
| G:gdino_sam2_glass - G:gdino_sam2_glass_dilate3 | -0.126 [-0.532, +0.264] | +0.108 | -0.176 | -0.542 | +0.139 | -0.161 | 2.161 | 7/13 | 39/76 |
| G:gdino_sam2_glass_dilate3 - G:oracle | -1.357 [-3.670, +0.417] | -1.335 | -1.627 | -1.706 | -1.311 | -0.808 | 3.177 | 7/13 | 45/76 |
| D[oracle] - F | -3.082 [-4.709, -1.566] | -3.263 | -2.674 | -3.046 | -3.394 | -3.032 | 1.847 | 12/13 | 60/76 |
| D[oracle] - G:oracle | -2.893 [-4.803, -1.162] | -2.998 | -2.893 | -3.417 | -2.758 | -2.401 | 2.277 | 11/13 | 57/76 |
| D[gdino_sam2_glass_dilate3] - F | +0.271 [-1.043, +1.607] | +0.089 | +0.678 | +0.307 | -0.041 | +0.320 | 1.847 | 7/13 | 37/76 |
| D[gdino_sam2_glass_dilate3] - G:gdino_sam2_glass_dilate3 | +1.816 [+0.460, +3.217] | +1.689 | +2.086 | +1.641 | +1.905 | +1.760 | 1.745 | 3/13 | 25/76 |
| D[gdino_sam2_glass] - F | +0.372 [-0.927, +1.712] | +0.191 | +0.780 | +0.408 | +0.060 | +0.422 | 1.847 | 7/13 | 36/76 |
| D[gdino_sam2_glass] - G:gdino_sam2_glass | +2.044 [+0.705, +3.471] | +1.683 | +2.364 | +2.285 | +1.867 | +2.022 | 1.489 | 3/13 | 24/76 |

Depth coverage (% of scorable reference glass pixels):

| Condition | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Lowest single frame |
|---|---:|---:|---:|---:|---:|---:|
| F | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| G:gdino_sam2_glass | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| G:gdino_sam2_glass_dilate3 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| G:oracle | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| D[oracle] | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| D[gdino_sam2_glass_dilate3] | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| D[gdino_sam2_glass] | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |

Frames whose scored pixel count differs between conditions or seeds: 0. MAE is computed over finite positive predictions, so on such frames the methods are not scored on identical pixels.
