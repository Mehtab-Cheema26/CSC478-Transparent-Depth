# Released TransCG camera intrinsics

Source: [TransCG dataset](https://graspnet.net/transcg), `transcg-info.zip`, retrieved December 6, 2026 via the existing pinned dataset mirror. The released files contain the 3 by 3 intrinsic matrices for the full-resolution camera images used here (1280 by 720).

| Camera | File | SHA-256 |
|---|---|---|
| D435 | 1-camIntrinsics-D435.npy | 46e233ee54ab30d07c24d5a4a039be9c1ff5425b4429b14238780d12e44432d3 |
| L515 | 2-camIntrinsics-L515.npy | 9008a25b717a1880d6997097abcc19b545bfde3f6659c5fd4c092f50bde9e3bf |

Original ZIP member names, CRCs, fixed mirror revision, matrices and sample depth-unit checks are in [release_inspection.json](release_inspection.json). Files are unchanged release bytes. Do not infer camera calibration from an image's dimensions or reuse these matrices at another resolution without an explicit pixel-coordinate transformation.

Dataset attribution: Hongjie Fang, Hao-Shu Fang, Sheng Xu and Cewu Lu, *TransCG: A Large-Scale Real-World Dataset for Transparent Object Depth Completion and a Grasping Baseline*, IEEE Robotics and Automation Letters, 2022, DOI [10.1109/LRA.2022.3183256](https://doi.org/10.1109/LRA.2022.3183256). The dataset authors release their data under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). These calibration files retain that attribution and license.

**Depth units matter:** divide released D435 PNG values by 1,000 and L515 values by 4,000. See the [confirmed audit](../../results/transcg_metric_l515_v1/README.md). Historical point clouds made using the old shared divisor would not have valid L515 metric scale.
