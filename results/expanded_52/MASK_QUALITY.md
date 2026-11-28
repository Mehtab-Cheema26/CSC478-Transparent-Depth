# Frozen 52-scene mask evaluation

Protocol SHA-256 `e0bde144e21cddb5f93de4024ed53e7aafa8fd4ac8bc724d006cac581001da2a`.

Means are per-frame averages. Intervals use 10,000 whole-scene bootstrap replicates, seed 0.

The 39-scene cohort excludes every pilot scene. The all-52 result includes the 13 scenes used in prompt selection.

| Cohort | Camera | Frames | Scenes | IoU, 95% CI | Precision, 95% CI | Recall, 95% CI | Empty |
|---|---|---:|---:|---|---|---|---:|
| new_39 | D435 | 390 | 39 | 39.80% [32.87, 46.90] | 77.28% [70.50, 83.51] | 41.82% [34.54, 49.25] | 57 |
| new_39 | L515 | 390 | 39 | 29.35% [24.10, 35.06] | 68.36% [59.89, 76.39] | 30.50% [25.00, 36.53] | 103 |
| new_39 | overall | 780 | 39 | 34.58% [28.88, 40.62] | 72.82% [66.26, 79.03] | 36.16% [30.19, 42.50] | 160 |
| all_52 | D435 | 518 | 52 | 41.89% [36.01, 48.02] | 79.19% [73.83, 84.17] | 44.09% [37.87, 50.58] | 65 |
| all_52 | L515 | 518 | 52 | 31.41% [26.70, 36.44] | 70.94% [64.16, 77.33] | 32.65% [27.70, 37.93] | 123 |
| all_52 | overall | 1036 | 52 | 36.65% [31.63, 41.89] | 75.06% [69.80, 80.09] | 38.37% [33.09, 43.85] | 188 |

Reference masks are the released files, including attached fixtures. Their optical transparency remains unresolved.

These are segmentation results. New depth runs remain on hold pending agreement on the pilot comparisons.
