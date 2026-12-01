# AnchorD control checks: PASSED

Device: NVIDIA GeForce RTX 4080 (gpu), scale 1.0. AnchorD commit: 040d835d9b2e78e6778cb71d90ec3d296033874c.
Tolerances (declared in code before running): pixel 1 mm, glass MAE 0.01 cm, initial s/b 1e-06.

| Check | Result | Worst pixel diff (mm) | Worst MAE diff (cm) | Detail |
|---|---|---:|---:|---|
| keys: one per (frame, seed), shared by all conditions, matching the declared rule | PASS | - | - | 8 frame/seed keys |
| seed control: changing the seed changes the starting estimate | PASS | - | - | 16/16 units have a different initial scale |
| empty smoke cases: F and G inputs equal (shape, dtype, NaN positions, bytes) | PASS | - | - | 8/8 pairs, all with zero mask pixels |
| empty smoke cases: F and G give matching depth | PASS | 0.000000 | 0.000000 | 8/8 pairs match |
| nonempty cases really change AnchorD's sensor input | PASS | - | - | 6/6 |
| repeat in a fresh process | PASS | 0.000000 | 0.000000 | 16/16 units match |
| method order reversed | PASS | 0.000000 | 0.000000 | 16/16 units match |
| frame order reversed | PASS | 0.000000 | 0.000000 | 16/16 units match |
| seed order reversed (different earlier calls) | PASS | 0.000000 | 0.000000 | 32/32 units match |
| resume: stopped run continues without redoing or losing units | PASS | - | - | stopped at 5, then ran 11 more |
| resume: results match the uninterrupted run | PASS | 0.000000 | 0.000000 | 16/16 units match |
| all 14 empty cases: F and G inputs equal (shape, dtype, NaN positions, bytes) | PASS | - | - | 56/56 pairs, all with zero mask pixels |
| all 14 empty cases: F and G give matching depth | PASS | 0.000000 | 0.000000 | 56/56 pairs match |
| a different frame list gives the same results for shared units | PASS | 0.000000 | 0.000000 | 12/12 units match |

Diagnostic (not pass/fail): with random state left uncontrolled, empty-mask F vs G largest pixel difference was 3127.888 mm.

## Seed effect on glass MAE (cm)

| Frame | Condition | Seed 0 | Seed 1 |
|---|---|---:|---:|
| 41_216_1 | F | 2.315 | 1.914 |
| 41_216_1 | G:gdino_sam2_glass | 4.614 | 3.923 |
| 41_216_1 | G:gdino_sam2_glass_dilate3 | 5.690 | 3.048 |
| 41_216_1 | G:oracle | 6.317 | 6.734 |
| 41_216_2 | F | 15.022 | 17.960 |
| 41_216_2 | G:gdino_sam2_glass | 15.189 | 10.863 |
| 41_216_2 | G:gdino_sam2_glass_dilate3 | 8.003 | 5.694 |
| 41_216_2 | G:oracle | 6.008 | 26.021 |
| 94_90_2 | F | 27.216 | 14.927 |
| 94_90_2 | G:gdino_sam2_glass | 27.216 | 14.927 |
| 94_90_2 | G:gdino_sam2_glass_dilate3 | 27.216 | 14.927 |
| 94_90_2 | G:oracle | 21.483 | 28.308 |
| 98_0_1 | F | 1.390 | 1.633 |
| 98_0_1 | G:gdino_sam2_glass | 1.390 | 1.633 |
| 98_0_1 | G:gdino_sam2_glass_dilate3 | 1.390 | 1.633 |
| 98_0_1 | G:oracle | 5.383 | 5.519 |

Median 15.5 s per AnchorD call (first call of each process excluded). AnchorD time for 152 frames: about 0.65 h per condition per seed.
