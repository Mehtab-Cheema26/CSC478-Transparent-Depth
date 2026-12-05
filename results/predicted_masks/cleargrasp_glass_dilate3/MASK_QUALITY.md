# ClearGrasp frozen mask evaluation

Prompt "glass", box 0.30, text 0.25, radius-3 elliptical dilation; no retuning.

Means are averages of per-frame scores. Reference masks are the released ClearGrasp masks.
Real-val is reported separately from real-test. The combined total is descriptive.

| Split | Camera | Frames | IoU | Precision | Recall | Empty |
|---|---|---:|---:|---:|---:|---:|
| all | all | 286 | 70.84% | 76.60% | 83.47% | 15 |
| real-test | d415 | 90 | 74.63% | 79.92% | 87.87% | 3 |
| real-test | d435 | 23 | 36.50% | 45.18% | 48.21% | 8 |
| real-val | d435 | 173 | 73.43% | 79.05% | 85.87% | 4 |
