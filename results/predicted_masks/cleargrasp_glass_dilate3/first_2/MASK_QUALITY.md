# ClearGrasp frozen mask evaluation

Prompt "glass", box 0.30, text 0.25, radius-3 elliptical dilation; no retuning.

Means are averages of per-frame scores. Reference masks are the released ClearGrasp masks.
Real-val is reported separately from real-test. The combined total is descriptive.

| Split | Camera | Frames | IoU | Precision | Recall | Empty |
|---|---|---:|---:|---:|---:|---:|
| all | all | 2 | 88.15% | 88.32% | 99.77% | 0 |
| real-test | d415 | 2 | 88.15% | 88.32% | 99.77% | 0 |
