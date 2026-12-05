# Glass in Depth

Mask-Aware Metric Depth Grounding for Transparent Objects

Mehtab Cheema and Rahul Guru Kiran | CSC 478 | December 5, 2026

**Report draft.** ClearGrasp depth comparisons are pending. Current controlled depth-map and calibrated point-cloud examples, and the instructor-requested Depth Pro comparison, are not yet supported by published artifacts. This document reports completed experiments only. [Submission checklist](SUBMISSION_CHECKLIST.md).

## Abstract

Transparent objects can cause depth cameras to return missing measurements or the depth of a background surface. We investigate whether excluding sensor readings in predicted transparent-object regions improves metric grounding of a frozen monocular depth prior. Grounding DINO and SAM 2.1 provide masks; Depth Anything 3 Mono provides relative depth. We evaluate robust global affine grounding with sensor fusion and mask-aware AnchorD optimization, without training or fine-tuning networks. On a 152-frame TransCG development pilot with five controlled seeds, predicted-mask AnchorD increases D435 glass mean absolute error (MAE) by 1.44 cm and decreases L515 MAE by 1.55 cm. The L515 reference-mask contrast is inconclusive, so the predicted-mask gain does not establish removal of corrupted glass constraints as its cause. Frozen segmentation reaches 34.58% mean intersection over union (IoU) on 780 frames from 39 additional TransCG scenes and 66.87% on 113 ClearGrasp real-test images. Standalone diagnostics show useful depth ordering in the monocular prior, while metric accuracy depends on calibration. On four diagnostic frames, complete steady-state processing averages 0.366 seconds with global grounding and 16.379 seconds with AnchorD. These findings support sensor- and method-dependent effects rather than a universal benefit from masking.

## 1. Problem and contribution

A robot that sees a glass but measures the wall behind it may plan a grasp at the wrong distance. Transparent surfaces can transmit, refract or reflect light, making raw RGB-D measurements unreliable. Our task is to take one colour image and raw sensor depth and produce corrected metric depth, using pretrained models without additional transparent-object training. Robotic manipulation motivates the task; we do not evaluate grasp success or operate a robot.

An RGB-based depth model can predict surfaces where a physical sensor has holes. However, our chosen Depth Anything 3 Mono (DA3) model produces relative depth, and its shape predictions can be wrong. Sensor readings help put that prediction into metres. If those readings are corrupted on glass, using them as constraints may distort the result. We ask whether selecting which sensor measurements to retain improves final depth, and whether that effect depends on the sensor and mask quality.

Our contribution is a controlled integration study rather than a new architecture: a frozen text-guided mask interface, separation of calibration and output replacement, repeated-seed AnchorD comparisons, and segmentation transfer to a second dataset. We preserve reference labels, original manifests and unsuccessful predictions. Evidence includes failure traces, prior-continuity checks and startup-inclusive timing.

## 2. Related work

ClearGrasp uses learned image-based surface normals, transparent-object masks and occlusion boundaries together with depth optimization [1]. DFNet, introduced with TransCG, learns RGB-D depth completion from colour images and inaccurate depth [2]. ReMake also combines learned transparent-object processing with monocular priors [7]. These methods learn task-specific components. Our completed ClearGrasp experiment uses the dataset, not the ClearGrasp network as an executed baseline.

Grounding DINO performs text-guided object detection [3], while SAM 2 supports promptable segmentation [4]. Their output selects suspect sensor pixels. DA3 supplies a separate geometric prior [5]. AnchorD grounds such a prior using sensor constraints and patch-wise optimization without updating network weights [6]. The networks were pretrained elsewhere; training-free here means no project-specific weight updates, not that the models were never trained or had never seen glass.

The instructor specifically requested a comparison with Depth Pro, a pretrained monocular metric-depth model [8]. No completed run was found in the published branches. That comparison remains unresolved; DA3 and AnchorD results cannot substitute for it.

## 3. System and methods

### 3.1 Independent mask and depth branches

The colour image enters two branches. Grounding DINO Tiny receives the image and text and returns boxes. SAM 2.1 Hiera Small receives the same image and retained boxes, producing masks. These are merged and optionally dilated. Independently, DA3 Mono Large predicts a dense relative-depth map. SAM does not estimate depth, and the mask does not remove pixels from DA3's input.

![System overview with independent mask and depth branches](reports/figures/final/system_overview.png)

Figure 1. The mask selects sensor measurements to withhold. DA3 still predicts every image location. Global and AnchorD grounding are alternatives with different output rules.

We compared `glass`, `transparent bottle` and `plastic cup` with no dilation and radius-3 dilation on the development pilot. The frozen setting is `glass`, box threshold 0.30, text threshold 0.25, Grounding DINO Tiny and SAM 2.1 Small. The box threshold filters model scores; it is not accuracy against a reference. Radius-3 dilation uses a 7 by 7 elliptical kernel to grow nonempty foreground by approximately three pixels. It cannot create foreground from an empty prediction.

### 3.2 Global metric grounding and output fusion

Let R be DA3 relative depth, S sensor depth, M the selected mask and V valid sensor pixels. Global grounding fits one scale s and offset b with a robust Huber loss, producing A = sR + b. Sensor measurements determine calibration, except in explicitly reference-fitted diagnostics.

| Method | Fitting measurements | Final output |
|---|---|---|
| C | All valid pixels V | Keep S on V; use A elsewhere |
| C2 | All V, same fit as C | Keep S only on V outside M; use A elsewhere |
| D | V outside M | Keep S only on V outside M; use A elsewhere |

C to C2 isolates output replacement; C2 to D measures the additional calibration change. In D, masked pixels receive grounded DA3 even if their sensor values are numerically valid. Unmasked valid pixels retain sensor depth, while unmasked holes receive grounded DA3. Exclusion therefore does not leave final pixels empty.

The repository retains raw sensor A, classical inpainting B and simplified patch-wise E/E0 baselines. E/E0 are separate from AnchorD's factor graph. Global methods use the historical sensor-validity range (0.1, 4) metres; AnchorD uses (0, 20) metres. Cross-family comparisons include that preprocessing difference.

### 3.3 AnchorD and random-state controls

F is ordinary AnchorD with valid sensor measurements and the prior. G marks sensor values inside M as missing before the same optimization. AnchorD adjusts local transformations under sensor and geometric constraints and returns its complete optimized map. It does not use the global branch's rule of copying retained sensor values into the final image.

Original uncontrolled F/G runs differed even when an empty mask made their inputs identical. Those comparisons are historical and cannot support masking conclusions. The current pilot resets a key per frame and seed, checks empty-mask equivalence, call-order independence and resume behavior, and records code, environment and input identities. It runs 152 frames with seeds 0 to 4 for F and three G conditions: predicted radius 3, predicted radius 0 and reference masks, totalling 3,040 calls.

The primary comparison is radius-3 G minus F. Matching keys do not force equal initial samples when a mask changes the valid-pixel pool, so this estimates the complete masking intervention rather than an effect isolated from initialization changes. All 140 recorded empty-mask F/G pairs agree in inputs and MAE. Separate passing GPU controls test array equivalence within declared tolerances; full arrays were not saved for every pilot call.

### 3.4 Data, metrics and uncertainty

| Set | Size | Role |
|---|---|---|
| TransCG development pilot | 152 frames, 13 scenes | Prompt selection and depth comparisons; 76 frames per camera |
| TransCG segmentation expansion | 1,036 frames, 52 scenes | Frozen masks only; 518 frames per camera |
| Additional-scene cohort within expansion | 780 frames, 39 scenes | Scenes excluded from project prompt selection |
| ClearGrasp real-test | 113 frames | 90 D415 and 23 D435 images |
| ClearGrasp real-val | 173 D435 frames | Separately reported validation segmentation |

The pilot contains 78 viewpoints. The expansion includes all 152 pilot frames, 104 extra frames in those 13 scenes and 780 in the additional scenes. These overlapping subsets must not be added as independent datasets. Additional scenes were excluded from our setting selection; absence from model pretraining cannot be established. ClearGrasp's 286 selected frames mix test and validation.

For predicted region P and reference T, precision is intersection/P, recall is intersection/T and IoU is intersection/union. Scores are averaged per frame with equal weight, retaining empty predictions. Released reference masks are scoring ground truth, but annotation conventions matter: TransCG includes attached fixtures whose optical transparency remains unresolved. We do not edit reference labels.

Depth is scored on transparent-object pixels with valid reference depth. MAE is primary; records also contain RMSE, relative error, threshold accuracies at 1.05/1.10/1.25 and finite-depth coverage. Current controlled F/G and D records have 100% scored-region coverage and matching pixel counts. This does not establish independent background accuracy.

For controlled depth, seeds are averaged within each frame before a frame-weighted whole-scene bootstrap, 10,000 replicates, seed 0. Expansion intervals also resample whole scenes. The 95% intervals concern sampled scenes conditional on chosen seeds; seeds are not additional scenes. Secondary contrasts and post-hoc mask-area groups are descriptive, with no multiplicity correction.

## 4. Results

### 4.1 TransCG segmentation

| Pilot prompt | IoU, radius 0 | IoU, radius 3 | Precision, radius 3 | Recall, radius 3 |
|---|---:|---:|---:|---:|
| Glass | 41.79% | 43.43% | 83.67% | 45.64% |
| Transparent bottle | 35.99% | 37.69% | 85.67% | 39.40% |
| Plastic cup | 34.21% | 35.88% | 88.99% | 37.20% |

Glass with radius 3 has the highest tested pilot IoU. Relative to undilated glass, IoU rises 1.64 percentage points and recall 2.56 points, while precision falls 2.54 points. Selecting a segmentation setting does not prove it is optimal for depth.

| Frozen cohort | Frames / scenes | IoU, 95% interval | Precision | Recall | Empty |
|---|---|---|---:|---:|---:|
| Additional 39 | 780 / 39 | 34.58% [28.88, 40.62] | 72.82% | 36.16% | 160 |
| All 52 | 1,036 / 52 | 36.65% [31.63, 41.89] | 75.06% | 38.37% | 188 |

All 152 repeated pilot masks reproduce pixel for pixel. In the additional scenes, 20.51% of predictions are empty. Among 620 nonempty predictions, precision averages 91.61% and recall 45.49%. Incomplete reference-region coverage persists even after excluding empty cases; conditional scores do not replace full-cohort scores.

Tracing all 14 pilot empties found no retained DINO boxes. Strongest raw query scores ranged from 0.1913 to 0.2980, below 0.30, so SAM was not called. Two nonempty controls also reproduced exactly. This identifies the immediate processing stage, not why scores were low or the cause of every expansion empty.

![Pilot empty and nonempty detector traces](reports/figures/expanded_52/pilot_diagnostic_examples.png)

Figure 2. Preserved pilot diagnostics. Green denotes reference-only pixels, red prediction-only pixels and yellow overlap. Nonempty predictions can miss substantial regions. These are segmentation illustrations, not controlled depth outputs.

### 4.2 Global and controlled AnchorD depth

| Method | D435 glass MAE (cm) | L515 glass MAE (cm) |
|---|---:|---:|
| C, no mask | 1.04 | 20.66 |
| C2, radius-3 output exclusion | 1.39 | 16.00 |
| D, radius-3 fit and output exclusion | 1.67 | 15.34 |
| D, reference-mask exclusion | 2.70 | 11.99 |
| F, controlled AnchorD | 2.394 | 15.074 |
| G, predicted radius 3 | 3.832 | 13.528 |
| G, predicted radius 0 | 3.727 | 13.401 |
| G, reference mask | 4.948 | 14.885 |

Global D reduces L515 MAE by 5.31 cm relative to C, or 25.7%, but increases D435 MAE by approximately 0.63 cm. Most of the L515 reduction occurs through output replacement, C to C2; excluding calibration inputs adds approximately 0.66 cm. These development results do not support a universal sensor-independent gain.

| Controlled G minus F | D435 difference, 95% interval (cm) | L515 difference, 95% interval (cm) |
|---|---|---|
| Predicted radius 3, primary | +1.438 [0.766, 2.247] | -1.546 [-2.498, -0.728] |
| Reference mask, secondary | +2.554 [1.762, 3.369] | -0.188 [-2.630, 2.683] |

Negative differences favour masking. The primary direction is consistent across all five seed means. Predicted G improves 10/13 scene means and 46/76 frame means on L515, versus 0/13 and 7/76 on D435. Seed variability remains material.

The L515 reference-mask interval includes zero. Predicted versus reference G is also inconclusive there: -1.357 cm [-3.670, 0.417]. We cannot claim predicted-mask superiority or isolate removal of corrupted glass constraints as the gain's cause. Radius-0 G slightly lowers mean error relative to radius 3 despite lower segmentation IoU, reinforcing that overlap and depth utility differ.

The old oracle D file lacks mask columns. After execution but before analysis, its check was amended to compare reproduced MAE, scored-pixel count, coverage and reference-mask area. All 152 frames matched. The protocol discloses this schema exception and its timing; the original file did not contain the missing fields.

### 4.3 Frozen masks on ClearGrasp

| Split | Camera | Frames | IoU | Precision | Recall | Empty |
|---|---|---:|---:|---:|---:|---:|
| Real-test | D415 | 90 | 74.63% | 79.92% | 87.87% | 3 |
| Real-test | D435 | 23 | 36.50% | 45.18% | 48.21% | 8 |
| Real-test combined | Both | 113 | 66.87% | 72.85% | 79.80% | 11 |
| Real-val | D435 | 173 | 73.43% | 79.05% | 85.87% | 4 |
| All, descriptive | Both | 286 | 70.84% | 76.60% | 83.47% | 15 |

The settings transfer without retuning. Test-only overlap is higher than on the additional TransCG scenes, but different images, resolutions and conventions prevent a paired algorithmic-improvement interpretation. The small test/D435 group is much weaker. Scene composition also differs, so this does not isolate a camera effect; D435 validation performance is substantially better than D435 test performance.

Every prediction is a full-resolution, single-channel binary PNG with a complete split/camera/image key. All-black files are retained. The 15 empties, 5.24% of all selected images, have not been traced. Nonempty outputs can also fail; at least one has zero IoU. Segmentation alone establishes no ClearGrasp depth benefit.

### 4.4 Standalone DA3 diagnostics

Original priors were unavailable in the mask account, so a separately identified cache was generated using pinned source and weights. All 152 prediction-file hashes match the historical pilot cache. The assessment below transforms the prior but never copies sensor pixels into its output.

| Prior assessment | D435 MAE (cm) | L515 MAE (cm) |
|---|---:|---:|
| Aligned using all valid sensor readings | 2.02 | 13.29 |
| Aligned outside the reference mask | 2.70 | 11.99 |
| Reference-fitted affine diagnostic | 1.46 | 5.67 |
| Constant mean-reference-depth diagnostic | 3.34 | 18.97 |

The first two rows calibrate from sensors; the second also uses a reference mask. The last two fit the scoring reference itself and are optimistic diagnostics, not deployable accuracy. Affine-fitted predictions improve over a constant-depth diagnostic. Mean within-frame Spearman correlations are 0.8485 for D435 and 0.9189 for L515; all are defined, with no negative fitted scales. This supports useful depth ordering, not guaranteed surface reconstruction.

Both sensor-aligned variants cover 100% of scored glass pixels. Reference-excluded MAEs reproduce historical global D on all 152 frames, maximum absolute difference 9.92e-16 metres against a declared 1e-10 tolerance. This checks prior continuity and calibration metrics, not historical AnchorD arrays.

### 4.5 Complete pipeline timing

Each timed call reads RGB/sensor depth, predicts a fresh mask, runs fresh DA3 and grounds depth. Four fixed smoke frames cover two cameras and empty/nonempty masks. After one nonempty warmup, three repetitions per frame give 12 observations per variant on an RTX 4080.

| Grounder | Mean frame time (s) | Range (s) | Startup (s) | Warmup (s) |
|---|---:|---:|---:|---:|
| Global D | 0.366 | 0.324 to 0.400 | 16.781 | 0.886 |
| AnchorD G | 16.379 | 10.331 to 22.464 | 21.126 | 69.862 |

| Mean stage (s) | Global D | AnchorD G |
|---|---:|---:|
| Input reading | 0.030 | 0.030 |
| DINO/SAM and dilation | 0.163 | 0.153 |
| DA3 inference and resize | 0.149 | 0.147 |
| Grounding | 0.024 | 16.049 |

AnchorD optimization dominates its time. CUDA is synchronized and optimized output materialized before timing ends. Startup includes initialization and cached model loading, excluding interpreter launch and downloads. Per-frame timings exclude scoring, reference-depth loading and output writing. Regenerated masks match preserved masks exactly. Four selected frames support diagnostic cost comparisons, not representative throughput or real-time claims.

### 4.6 ClearGrasp depth: pending

No completed ClearGrasp depth tables or controlled F/G analysis are available in the reviewed published branches. The pending work must use the frozen manifest and masks, separate test from validation, record seeds/solver settings and disclose the reported GPU tolerance exception. It should supply C/C2/D and repeated-seed F/G errors, coverage, paired contrasts and uncertainty appropriate to the sample grouping. No cross-dataset depth-improvement claim is made here.

## 5. Limitations and remaining commitments

The 13-scene depth pilot is a development set also used for prompt selection, not held-out confirmation. Additional TransCG scenes evaluate segmentation only; depth there remains on hold. Neither dataset proves absence from model pretraining. Independent background accuracy and robotic grasp success are unmeasured.

Reference annotations do not prove every included fixture is transparent. Exclusions can remove useful readings or change AnchorD initialization. Conditional precision, IoU and depth error measure different properties, especially when a sensor is already accurate.

Old uncontrolled depth illustrations remain historical. Current controlled depth maps and calibrated point clouds need selected-frame exports with genuine camera intrinsics; segmentation overlays cannot satisfy that commitment. Depth Pro also remains unperformed in the reviewed evidence. Final submission should complete these tasks or explicitly disclose their absence. Instructor acceptance of reduced scope has not been established.

## 6. Reproducibility and evidence

Frozen manifests, mask protocols, PNGs, hashes and controlled records are committed. New data and outputs use separate paths. [REPRODUCING.md](REPRODUCING.md) documents checks and lab continuation. Raw images, weights, caches and environments are not all included in Git; local integrity checks do not replace independent inference or pixel rescoring.

Segmentation uses `IDEA-Research/grounding-dino-tiny` revision `a2bb814dd30d776dcf7e30523b00659f4f141c71` and `facebook/sam2.1-hiera-small` revision `ee5bba1d82bb8749febdf90f45e84b687142ba03`. DA3 source is `10c00f31ea73211019a3095226d60627922bb9d9`, with `depth-anything/DA3MONO-LARGE` weights at `f465978e618db8cc79c83b8bbf24964857db1875`. AnchorD source is `040d835d9b2e78e6778cb71d90ec3d296033874c`.

New diagnostics use Python 3.12.16, PyTorch 2.8.0+cu126, Transformers 4.57.1, NumPy 1.26.4 and JAX/jaxlib 0.7.1. Per-run identities remain authoritative. Timing uses seed 0, JAX x64, deterministic GPU-operation flags and disabled GPU autotuning. Its newer driver means no claim of bitwise AnchorD reproducibility across drivers.

| Evidence | Location |
|---|---|
| Pilot masks and expansion | [MASK_RESULTS.md](MASK_RESULTS.md), [EXPANDED_MASK_RESULTS.md](EXPANDED_MASK_RESULTS.md) |
| Detector traces | [MASK_DIAGNOSTICS.md](MASK_DIAGNOSTICS.md) |
| All controlled depth calls and analysis | [analysis](results/anchord_pilot_v1/analysis.md), [records](results/anchord_pilot_v1/rows.jsonl) |
| Controls and schema amendment | [ANCHORD_CONTROLS.md](ANCHORD_CONTROLS.md), [protocol](controls/anchord_pilot_v1/PROTOCOL.md) |
| ClearGrasp segmentation | [CLEARGRASP_MASK_RESULTS.md](CLEARGRASP_MASK_RESULTS.md) |
| Prior and runtime artifacts | [DA3_AND_RUNTIME_RESULTS.md](DA3_AND_RUNTIME_RESULTS.md) |
| Completion status | [PROJECT_STATUS.md](PROJECT_STATUS.md), [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) |

Mehtab led masks, acquisition, expansion, failure diagnostics and the new prior/timing checks. Rahul led depth-method implementation and controlled depth experiments. Interpretation and report integration are shared.

## 7. Conclusion

Masking is not uniformly beneficial. It improves L515 depth in the declared predicted-mask comparisons and harms D435. Frozen masks transfer to ClearGrasp with uneven subgroup performance, while empty predictions and incomplete coverage remain limitations. Controlled seeds, separate calibration/output interventions and explicit dataset splits are essential to interpretation. ClearGrasp depth results and remaining listed deliverables are needed before calling the full proposal complete.

## References

[1] Sajjan et al. ClearGrasp: 3D Shape Estimation of Transparent Objects for Manipulation. ICRA, 2020. [Paper](https://arxiv.org/abs/1910.02550).

[2] Fang et al. TransCG: A Large-Scale Real-World Dataset for Transparent Object Depth Completion and a Grasping Baseline. IEEE Robotics and Automation Letters, 2022. [Paper](https://arxiv.org/abs/2202.08471), [dataset](https://graspnet.net/transcg).

[3] Liu et al. Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection. ECCV, 2024. [Paper](https://arxiv.org/abs/2303.05499).

[4] Ravi et al. SAM 2: Segment Anything in Images and Videos. ICLR, 2025. [Paper](https://arxiv.org/abs/2408.00714).

[5] Lin et al. Depth Anything 3: Recovering the Visual Space from Any Views. 2025. [Paper](https://arxiv.org/abs/2511.10647), [Mono model card](https://huggingface.co/depth-anything/DA3MONO-LARGE).

[6] Dorer et al. AnchorD: Metric Grounding of Monocular Depth Using Factor Graphs. 2026. [Paper](https://arxiv.org/abs/2605.02667).

[7] Cheng et al. Rethinking Transparent Object Grasping: Depth Completion with Monocular Depth Estimation and Instance Mask (ReMake). IEEE Robotics and Automation Letters, 2026. [Paper](https://arxiv.org/abs/2508.02507).

[8] Bochkovskii et al. Depth Pro: Sharp Monocular Metric Depth in Less Than a Second. ICLR, 2025. [Paper](https://arxiv.org/abs/2410.02073).
