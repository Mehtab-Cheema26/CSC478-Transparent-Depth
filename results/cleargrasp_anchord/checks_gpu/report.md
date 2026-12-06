# ClearGrasp AnchorD control checks: FAILED

Frames cg_real-test_d415_000000000, cg_real-test_d415_000000045, cg_real-test_d435_000000000, cg_real-val_d435_000000086; seeds 0 and 1; conditions F, G:empty, G:oracle; scale 1.0; device cuda.
Tolerances: pixel 1 mm, glass MAE 0.01 cm, initial s/b 1e-06.

| Check | Result | Worst pixel diff (mm) | Worst MAE diff (cm) | Detail |
|---|---|---:|---:|---|
| keys follow the declared rule and are shared by all conditions | PASS | 0.000000 | 0.000000 | 24 units |
| changing the seed changes the initial estimate | PASS | 0.000000 | 0.000000 | 4/4 frames |
| G:empty inputs equal F (shape, dtype, NaN positions, bytes) | PASS | 0.000000 | 0.000000 | 8/8 |
| G:empty depth matches F | PASS | 0.000000 | 0.000000 | 8/8 |
| the reference mask really changes AnchorD's sensor input | PASS | 0.000000 | 0.000000 | 8/8 |
| repeat in a fresh process, frames and methods reversed | FAIL | 4.869324 | 0.003992 | 21/24 units match |
| seed order reversed | FAIL | 4.907141 | 0.004005 | 23/24 units match |
| resume after interruption matches the uninterrupted run | FAIL | 4.912095 | 0.003997 | 21/24 units match |

Median 9.1 s per AnchorD call in the reference pass (first call included).
