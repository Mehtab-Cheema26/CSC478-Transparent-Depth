Frames compared: 152 (dropped because missing from some condition: 0). Errors are MAE in cm on ground-truth glass pixels.

## MAE by mask condition
| subset   | condition   |   mask_iou |      F |     C2 |      D |      E |      G |
|:---------|:------------|-----------:|-------:|-------:|-------:|-------:|-------:|
| all      | gt_erode15  |      0.681 |  8.677 |  8.274 |  8.146 |  9.052 |  9.07  |
| all      | gt_erode7   |      0.844 |  8.677 |  7.83  |  7.619 |  8.216 |  9.464 |
| all      | gt_erode3   |      0.934 |  8.677 |  7.678 |  7.41  |  7.646 |  9.513 |
| all      | oracle      |      1     |  8.677 |  7.656 |  7.347 |  7.359 |  9.648 |
| all      | gt_dilate3  |      0.94  |  8.677 |  7.656 |  7.363 |  7.337 |  9.99  |
| all      | gt_dilate7  |      0.869 |  8.677 |  7.656 |  7.406 |  7.415 | 10.087 |
| all      | gt_dilate15 |      0.763 |  8.677 |  7.656 |  7.473 |  7.439 | 10.29  |
| D435     | gt_erode15  |      0.688 |  2.431 |  1.707 |  2.099 |  1.584 |  3.966 |
| D435     | gt_erode7   |      0.847 |  2.431 |  1.862 |  2.418 |  1.745 |  4.471 |
| D435     | gt_erode3   |      0.936 |  2.431 |  1.952 |  2.592 |  1.978 |  4.772 |
| D435     | oracle      |      1     |  2.431 |  2.022 |  2.703 |  2.21  |  4.894 |
| D435     | gt_dilate3  |      0.941 |  2.431 |  2.022 |  2.72  |  2.488 |  5.122 |
| D435     | gt_dilate7  |      0.871 |  2.431 |  2.022 |  2.736 |  2.705 |  5.098 |
| D435     | gt_dilate15 |      0.765 |  2.431 |  2.022 |  2.747 |  2.737 |  5.151 |
| L515     | gt_erode15  |      0.674 | 14.924 | 14.841 | 14.193 | 16.52  | 14.174 |
| L515     | gt_erode7   |      0.84  | 14.924 | 13.798 | 12.821 | 14.686 | 14.457 |
| L515     | gt_erode3   |      0.933 | 14.924 | 13.404 | 12.228 | 13.314 | 14.255 |
| L515     | oracle      |      1     | 14.924 | 13.291 | 11.992 | 12.508 | 14.403 |
| L515     | gt_dilate3  |      0.939 | 14.924 | 13.291 | 12.007 | 12.185 | 14.858 |
| L515     | gt_dilate7  |      0.867 | 14.924 | 13.291 | 12.076 | 12.125 | 15.076 |
| L515     | gt_dilate15 |      0.76  | 14.924 | 13.291 | 12.2   | 12.141 | 15.429 |

## Paired differences, 95% CI (cm), bootstrap over scenes; negative = first is better. Not corrected for multiple comparisons.
| subset   | condition   | comparison             |   diff_cm |   ci_low |   ci_high | clear   |
|:---------|:------------|:-----------------------|----------:|---------:|----------:|:--------|
| all      | gt_erode15  | G - F                  |      0.39 |    -0.69 |      1.78 | no      |
| all      | gt_erode15  | D - C2                 |     -0.13 |    -0.38 |      0.15 | no      |
| all      | gt_erode15  | D - D with oracle mask |      0.8  |     0.42 |      1.19 | yes     |
| all      | gt_erode15  | G - G with oracle mask |     -0.58 |    -1.23 |     -0.02 | yes     |
| all      | gt_erode7   | G - F                  |      0.79 |    -0.18 |      1.96 | no      |
| all      | gt_erode7   | D - C2                 |     -0.21 |    -0.53 |      0.11 | no      |
| all      | gt_erode7   | D - D with oracle mask |      0.27 |     0.11 |      0.43 | yes     |
| all      | gt_erode7   | G - G with oracle mask |     -0.18 |    -0.6  |      0.19 | no      |
| all      | gt_erode3   | G - F                  |      0.84 |    -0.37 |      2.21 | no      |
| all      | gt_erode3   | D - C2                 |     -0.27 |    -0.61 |      0.08 | no      |
| all      | gt_erode3   | D - D with oracle mask |      0.06 |    -0    |      0.13 | no      |
| all      | gt_erode3   | G - G with oracle mask |     -0.13 |    -0.77 |      0.43 | no      |
| all      | oracle      | G - F                  |      0.97 |    -0.25 |      2.4  | no      |
| all      | oracle      | D - C2                 |     -0.31 |    -0.67 |      0.04 | no      |
| all      | gt_dilate3  | G - F                  |      1.31 |    -0    |      2.82 | no      |
| all      | gt_dilate3  | D - C2                 |     -0.29 |    -0.66 |      0.06 | no      |
| all      | gt_dilate3  | D - D with oracle mask |      0.02 |     0.01 |      0.03 | yes     |
| all      | gt_dilate3  | G - G with oracle mask |      0.34 |    -0.2  |      0.84 | no      |
| all      | gt_dilate7  | G - F                  |      1.41 |     0.14 |      3    | yes     |
| all      | gt_dilate7  | D - C2                 |     -0.25 |    -0.62 |      0.11 | no      |
| all      | gt_dilate7  | D - D with oracle mask |      0.06 |     0.03 |      0.09 | yes     |
| all      | gt_dilate7  | G - G with oracle mask |      0.44 |     0.02 |      0.89 | yes     |
| all      | gt_dilate15 | G - F                  |      1.61 |     0.33 |      3.08 | yes     |
| all      | gt_dilate15 | D - C2                 |     -0.18 |    -0.56 |      0.18 | no      |
| all      | gt_dilate15 | D - D with oracle mask |      0.13 |     0.07 |      0.18 | yes     |
| all      | gt_dilate15 | G - G with oracle mask |      0.64 |     0.16 |      1.13 | yes     |
| D435     | gt_erode15  | G - F                  |      1.54 |     0.96 |      2.12 | yes     |
| D435     | gt_erode15  | D - C2                 |      0.39 |     0.23 |      0.57 | yes     |
| D435     | gt_erode15  | D - D with oracle mask |     -0.6  |    -0.79 |     -0.45 | yes     |
| D435     | gt_erode15  | G - G with oracle mask |     -0.93 |    -1.32 |     -0.57 | yes     |
| D435     | gt_erode7   | G - F                  |      2.04 |     1.36 |      2.73 | yes     |
| D435     | gt_erode7   | D - C2                 |      0.56 |     0.32 |      0.79 | yes     |
| D435     | gt_erode7   | D - D with oracle mask |     -0.28 |    -0.37 |     -0.22 | yes     |
| D435     | gt_erode7   | G - G with oracle mask |     -0.42 |    -0.69 |     -0.19 | yes     |
| D435     | gt_erode3   | G - F                  |      2.34 |     1.58 |      3.14 | yes     |
| D435     | gt_erode3   | D - C2                 |      0.64 |     0.37 |      0.91 | yes     |
| D435     | gt_erode3   | D - D with oracle mask |     -0.11 |    -0.14 |     -0.09 | yes     |
| D435     | gt_erode3   | G - G with oracle mask |     -0.12 |    -0.24 |      0.01 | no      |
| D435     | oracle      | G - F                  |      2.46 |     1.6  |      3.35 | yes     |
| D435     | oracle      | D - C2                 |      0.68 |     0.4  |      0.97 | yes     |
| D435     | gt_dilate3  | G - F                  |      2.69 |     1.85 |      3.56 | yes     |
| D435     | gt_dilate3  | D - C2                 |      0.7  |     0.41 |      1    | yes     |
| D435     | gt_dilate3  | D - D with oracle mask |      0.02 |     0.01 |      0.02 | yes     |
| D435     | gt_dilate3  | G - G with oracle mask |      0.23 |     0.12 |      0.37 | yes     |
| D435     | gt_dilate7  | G - F                  |      2.67 |     1.82 |      3.55 | yes     |
| D435     | gt_dilate7  | D - C2                 |      0.71 |     0.42 |      1.02 | yes     |
| D435     | gt_dilate7  | D - D with oracle mask |      0.03 |     0.02 |      0.04 | yes     |
| D435     | gt_dilate7  | G - G with oracle mask |      0.2  |     0.12 |      0.29 | yes     |
| D435     | gt_dilate15 | G - F                  |      2.72 |     1.86 |      3.61 | yes     |
| D435     | gt_dilate15 | D - C2                 |      0.73 |     0.43 |      1.03 | yes     |
| D435     | gt_dilate15 | D - D with oracle mask |      0.04 |     0.03 |      0.06 | yes     |
| D435     | gt_dilate15 | G - G with oracle mask |      0.26 |     0.16 |      0.35 | yes     |
| L515     | gt_erode15  | G - F                  |     -0.75 |    -2.76 |      1.82 | no      |
| L515     | gt_erode15  | D - C2                 |     -0.65 |    -1.16 |     -0.15 | yes     |
| L515     | gt_erode15  | D - D with oracle mask |      2.2  |     1.41 |      3    | yes     |
| L515     | gt_erode15  | G - G with oracle mask |     -0.23 |    -1.61 |      1.05 | no      |
| L515     | gt_erode7   | G - F                  |     -0.47 |    -2.4  |      1.79 | no      |
| L515     | gt_erode7   | D - C2                 |     -0.98 |    -1.62 |     -0.39 | yes     |
| L515     | gt_erode7   | D - D with oracle mask |      0.83 |     0.49 |      1.15 | yes     |
| L515     | gt_erode7   | G - G with oracle mask |      0.05 |    -0.83 |      0.9  | no      |
| L515     | gt_erode3   | G - F                  |     -0.67 |    -3.11 |      2    | no      |
| L515     | gt_erode3   | D - C2                 |     -1.18 |    -1.89 |     -0.55 | yes     |
| L515     | gt_erode3   | D - D with oracle mask |      0.24 |     0.1  |      0.36 | yes     |
| L515     | gt_erode3   | G - G with oracle mask |     -0.15 |    -1.37 |      0.98 | no      |
| L515     | oracle      | G - F                  |     -0.52 |    -3.01 |      2.29 | no      |
| L515     | oracle      | D - C2                 |     -1.3  |    -2.05 |     -0.64 | yes     |
| L515     | gt_dilate3  | G - F                  |     -0.07 |    -2.73 |      2.91 | no      |
| L515     | gt_dilate3  | D - C2                 |     -1.28 |    -2.04 |     -0.61 | yes     |
| L515     | gt_dilate3  | D - D with oracle mask |      0.01 |    -0.01 |      0.04 | no      |
| L515     | gt_dilate3  | G - G with oracle mask |      0.45 |    -0.62 |      1.43 | no      |
| L515     | gt_dilate7  | G - F                  |      0.15 |    -2.42 |      3.25 | no      |
| L515     | gt_dilate7  | D - C2                 |     -1.21 |    -2    |     -0.54 | yes     |
| L515     | gt_dilate7  | D - D with oracle mask |      0.08 |     0.03 |      0.14 | yes     |
| L515     | gt_dilate7  | G - G with oracle mask |      0.67 |    -0.19 |      1.58 | no      |
| L515     | gt_dilate15 | G - F                  |      0.5  |    -2.13 |      3.4  | no      |
| L515     | gt_dilate15 | D - C2                 |     -1.09 |    -1.89 |     -0.41 | yes     |
| L515     | gt_dilate15 | D - D with oracle mask |      0.21 |     0.09 |      0.33 | yes     |
| L515     | gt_dilate15 | G - G with oracle mask |      1.03 |     0.08 |      2    | yes     |
