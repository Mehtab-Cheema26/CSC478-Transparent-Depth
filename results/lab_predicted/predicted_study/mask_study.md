Frames compared: 152 (dropped because missing from some condition: 0). Errors are MAE in cm on ground-truth glass pixels.

## MAE by mask condition
| subset   | condition                |   mask_iou |      F |     C2 |      D |      E |      G |
|:---------|:-------------------------|-----------:|-------:|-------:|-------:|-------:|-------:|
| all      | oracle                   |      1     |  8.677 |  7.656 |  7.347 |  7.359 |  9.648 |
| all      | gdino_sam2_glass         |      0.418 |  8.677 |  8.714 |  8.533 |  8.774 |  8.184 |
| all      | gdino_sam2_glass_dilate3 |      0.434 |  8.677 |  8.698 |  8.509 |  8.798 |  8.534 |
| D435     | oracle                   |      1     |  2.431 |  2.022 |  2.703 |  2.21  |  4.894 |
| D435     | gdino_sam2_glass         |      0.466 |  2.431 |  1.359 |  1.62  |  1.284 |  3.741 |
| D435     | gdino_sam2_glass_dilate3 |      0.482 |  2.431 |  1.391 |  1.674 |  1.623 |  3.758 |
| L515     | oracle                   |      1     | 14.924 | 13.291 | 11.992 | 12.508 | 14.403 |
| L515     | gdino_sam2_glass         |      0.37  | 14.924 | 16.07  | 15.446 | 16.264 | 12.626 |
| L515     | gdino_sam2_glass_dilate3 |      0.387 | 14.924 | 16.004 | 15.344 | 15.972 | 13.31  |

## Paired differences, 95% CI (cm), bootstrap over scenes; negative = first is better. Not corrected for multiple comparisons.
| subset   | condition                | comparison             |   diff_cm |   ci_low |   ci_high | clear   |
|:---------|:-------------------------|:-----------------------|----------:|---------:|----------:|:--------|
| all      | oracle                   | G - F                  |      0.97 |    -0.25 |      2.4  | no      |
| all      | oracle                   | D - C2                 |     -0.31 |    -0.67 |      0.04 | no      |
| all      | gdino_sam2_glass         | G - F                  |     -0.49 |    -1.08 |      0    | no      |
| all      | gdino_sam2_glass         | D - C2                 |     -0.18 |    -0.34 |     -0.05 | yes     |
| all      | gdino_sam2_glass         | D - D with oracle mask |      1.19 |     0.36 |      2.05 | yes     |
| all      | gdino_sam2_glass         | G - G with oracle mask |     -1.46 |    -2.81 |     -0.37 | yes     |
| all      | gdino_sam2_glass_dilate3 | G - F                  |     -0.14 |    -0.76 |      0.44 | no      |
| all      | gdino_sam2_glass_dilate3 | D - C2                 |     -0.19 |    -0.35 |     -0.05 | yes     |
| all      | gdino_sam2_glass_dilate3 | D - D with oracle mask |      1.16 |     0.34 |      2    | yes     |
| all      | gdino_sam2_glass_dilate3 | G - G with oracle mask |     -1.11 |    -2.59 |      0.05 | no      |
| D435     | oracle                   | G - F                  |      2.46 |     1.6  |      3.35 | yes     |
| D435     | oracle                   | D - C2                 |      0.68 |     0.4  |      0.97 | yes     |
| D435     | gdino_sam2_glass         | G - F                  |      1.31 |     0.62 |      2.13 | yes     |
| D435     | gdino_sam2_glass         | D - C2                 |      0.26 |     0.12 |      0.43 | yes     |
| D435     | gdino_sam2_glass         | D - D with oracle mask |     -1.08 |    -1.43 |     -0.78 | yes     |
| D435     | gdino_sam2_glass         | G - G with oracle mask |     -1.15 |    -1.72 |     -0.62 | yes     |
| D435     | gdino_sam2_glass_dilate3 | G - F                  |      1.33 |     0.61 |      2.19 | yes     |
| D435     | gdino_sam2_glass_dilate3 | D - C2                 |      0.28 |     0.13 |      0.46 | yes     |
| D435     | gdino_sam2_glass_dilate3 | D - D with oracle mask |     -1.03 |    -1.38 |     -0.72 | yes     |
| D435     | gdino_sam2_glass_dilate3 | G - G with oracle mask |     -1.14 |    -1.7  |     -0.64 | yes     |
| L515     | oracle                   | G - F                  |     -0.52 |    -3.01 |      2.29 | no      |
| L515     | oracle                   | D - C2                 |     -1.3  |    -2.05 |     -0.64 | yes     |
| L515     | gdino_sam2_glass         | G - F                  |     -2.3  |    -3.68 |     -1.1  | yes     |
| L515     | gdino_sam2_glass         | D - C2                 |     -0.62 |    -1.01 |     -0.3  | yes     |
| L515     | gdino_sam2_glass         | D - D with oracle mask |      3.45 |     1.78 |      5.16 | yes     |
| L515     | gdino_sam2_glass         | G - G with oracle mask |     -1.78 |    -4.05 |      0.14 | no      |
| L515     | gdino_sam2_glass_dilate3 | G - F                  |     -1.61 |    -2.94 |     -0.45 | yes     |
| L515     | gdino_sam2_glass_dilate3 | D - C2                 |     -0.66 |    -1.06 |     -0.32 | yes     |
| L515     | gdino_sam2_glass_dilate3 | D - D with oracle mask |      3.35 |     1.7  |      5.03 | yes     |
| L515     | gdino_sam2_glass_dilate3 | G - G with oracle mask |     -1.09 |    -3.66 |      0.99 | no      |
