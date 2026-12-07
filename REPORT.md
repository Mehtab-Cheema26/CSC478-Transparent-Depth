# Glass in Depth

**December 7 supplement available:** the [corrected L515 experiment is complete and reviewed](results/transcg_metric_l515_v1/README.md). Primary AnchorD G minus F is -0.197 cm [-0.426, +0.016], inconclusive; global C to D improves from 5.155 to 3.817 cm. This December 6 report draft and its Word/PDF exports have not yet been fully edited to integrate the new supplement. References below to a pending L515 rerun describe the earlier audit state. Use the corrected supplement for current L515 findings; the historical centimetre claims remain withdrawn.

Mask-Aware Metric Depth Grounding for Transparent Objects

Mehtab Cheema and Rahul Guru Kiran | CSC 478 | December 6, 2026

**Report draft, metric-unit correction required.** A December 6 audit confirmed that the historical TransCG loader divides L515 PNG values by 1,000 rather than the official 4,000. The L515 depth findings below are preserved historical records, not validated centimetre results. Unit-corrected runs are pending; do not use the earlier L515 benefit as a final conclusion. D435 conversion and segmentation are unaffected by this specific mismatch; ClearGrasp uses a separate loader. See the [depth-unit audit](TRANSCG_DEPTH_UNITS_AUDIT.md) and [submission checklist](SUBMISSION_CHECKLIST.md).

## Abstract

Transparent objects can cause depth cameras to return missing measurements or the depth of a background surface. We investigate whether excluding sensor readings in predicted transparent-object regions improves grounding of a frozen monocular prior. Grounding DINO and SAM 2.1 provide masks; Depth Anything 3 Mono provides relative depth. We evaluate robust global alignment and AnchorD without network training. On a 152-frame TransCG development pilot with five controlled seeds, predicted-mask AnchorD increases D435 glass mean absolute error (MAE) by 1.44 cm. The previously reported L515 improvement requires re-evaluation: a camera-specific depth-unit error was found after the original analysis. Frozen segmentation reaches 34.58% mean intersection over union on 39 additional TransCG scenes and 66.87% on 113 ClearGrasp test images. ClearGrasp predicted-mask AnchorD increases MAE by 0.10 cm on D415 test and 1.09 cm on D435 validation, with an inconclusive D435-test contrast; reference masks do not reverse the pattern. Those intervals assume independent frames and may understate uncertainty. The completed records support limits to masking, but corrected TransCG L515 experiments are required before final cross-sensor conclusions.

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

The repository retains raw sensor A, classical inpainting B and simplified patch-wise E/E0 baselines. E/E0 are separate from AnchorD's factor graph. Historical global methods use numerical sensor-validity limits (0.1, 4), and AnchorD uses (0, 20), intended as metres. The L515 conversion error means those limits did not correspond to their intended physical distances. Cross-family comparisons also include the different validity filters.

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
| ClearGrasp real-test | 113 frames | 90 D415 and 23 D435; frozen masks and depth comparisons |
| ClearGrasp real-val | 173 D435 frames | Separately reported validation masks and depth |

The pilot contains 78 viewpoints. The expansion includes all 152 pilot frames, 104 extra frames in those 13 scenes and 780 in the additional scenes. These overlapping subsets must not be added as independent datasets. Additional scenes were excluded from our setting selection; absence from model pretraining cannot be established. ClearGrasp's 286 selected frames mix test and validation.

For predicted region P and reference T, precision is intersection/P, recall is intersection/T and IoU is intersection/union. Scores are averaged per frame with equal weight, retaining empty predictions. Released reference masks are scoring ground truth, but annotation conventions matter: TransCG includes attached fixtures whose optical transparency remains unresolved. We do not edit reference labels.

Depth is scored on transparent-object pixels with valid reference depth. MAE is primary; records also contain RMSE, relative error, threshold accuracies at 1.05/1.10/1.25 and finite-depth coverage. Historical controlled F/G and D records have 100% scored-region coverage and matching pixel counts. This verifies scoring support, not correct unit decoding. The official loader applies divisors of 1,000 for D435 and 4,000 for L515 to both sensor and reference PNGs [9]; our historical shared divisor was 1,000. Released sample hashes confirm the mismatch applies to the evaluated inputs. Differences use unrounded values; independent background accuracy is not established.

For controlled TransCG depth, seeds are averaged within each frame before a frame-weighted whole-scene bootstrap, 10,000 replicates, seed 0. Expansion intervals also resample whole scenes. These 95% intervals concern sampled scenes conditional on chosen seeds; seeds are not additional scenes. ClearGrasp has no scene grouping in the manifest, so its depth intervals instead resample individual seed-averaged frames, 10,000 replicates from bootstrap seed 0. Related images may be dependent, making those intervals too narrow. Test and validation remain separate. Secondary contrasts and post-hoc mask-area groups are descriptive, with no multiplicity correction.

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

### 4.2 Historical TransCG depth: L515 units invalidated

The L515 column and contrasts in this subsection use the erroneous historical scale. They retain the numerical analysis for provenance and must not be interpreted as physical centimetres. Dividing displayed numbers by four does not establish a correctly evaluated method because filtering and optimization also used incorrectly scaled inputs. Corrected runs and uncertainty estimates are pending.

| Method | D435 glass MAE (cm) | L515 legacy value, invalid cm label |
|---|---:|---:|
| C, no mask | 1.04 | 20.66 |
| C2, radius-3 output exclusion | 1.39 | 16.00 |
| D, radius-3 fit and output exclusion | 1.67 | 15.34 |
| D, reference-mask exclusion | 2.70 | 11.99 |
| F, controlled AnchorD | 2.394 | 15.074 |
| G, predicted radius 3 | 3.832 | 13.528 |
| G, predicted radius 0 | 3.727 | 13.401 |
| G, reference mask | 4.948 | 14.885 |

Global D increases D435 MAE by approximately 0.63 cm relative to C. The historical L515 analysis reported a reduction on its old scale, mainly through output replacement, but this is not a valid physical-accuracy claim after the unit audit. Corrected decoding changes the sensor values admitted to calibration as well as the optimization residuals.

| Controlled G minus F | D435 difference, 95% interval (cm) | L515 legacy contrast, invalid cm label |
|---|---|---|
| Predicted radius 3, primary | +1.438 [0.766, 2.247] | -1.546 [-2.498, -0.728] |
| Reference mask, secondary | +2.554 [1.762, 3.369] | -0.188 [-2.630, 2.683] |

Negative differences favour masking in the retained numerical records. Predicted G improves 0/13 scene means and 7/76 frame means on D435. The previously reported L515 direction, wins and intervals concern the legacy-scaled computation; they require a unit-corrected evaluation. Seed variability remains a separate issue.

The historical L515 reference-mask and predicted-versus-reference contrasts were inconclusive even before the unit issue was identified. Neither those contrasts nor the earlier apparent benefit establishes the corrected method's behavior. On D435, radius-0 G slightly lowers mean error relative to radius 3 despite lower segmentation IoU, reinforcing that overlap and depth utility differ.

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

Every prediction is a full-resolution, single-channel binary PNG with a complete split/camera/image key. All-black files are retained. The 15 empties, 5.24% of all selected images, have not been traced. Nonempty outputs can also fail; at least one has zero IoU. The separate depth comparisons in Section 4.6 are needed to assess their downstream utility.

### 4.4 Standalone DA3 diagnostics

Original priors were unavailable in the mask account, so a separately identified cache was generated using pinned source and weights. All 152 prediction-file hashes match the historical pilot cache. The assessment below transforms the prior but never copies sensor pixels into its output.

| Prior assessment | D435 MAE (cm) | L515 legacy value, invalid cm label |
|---|---:|---:|
| Aligned using all valid sensor readings | 2.02 | 13.29 |
| Aligned outside the reference mask | 2.70 | 11.99 |
| Reference-fitted affine diagnostic | 1.46 | 5.67 |
| Constant mean-reference-depth diagnostic | 3.34 | 18.97 |

The first two rows calibrate from sensors; the second also uses a reference mask. The last two fit the scoring reference itself and are optimistic diagnostics, not deployable accuracy. Affine-fitted predictions improve over a constant-depth diagnostic. Mean within-frame Spearman correlations are 0.8485 for D435 and 0.9189 for L515; all are defined, with no negative fitted scales. This supports useful depth ordering, not guaranteed surface reconstruction.

Both sensor-aligned variants cover 100% of scored glass pixels. Reference-excluded MAEs reproduce historical global D on all 152 frames, maximum absolute difference 9.92e-16 in the loader's numerical units against a declared 1e-10 tolerance. This establishes continuity of the old computation, not correct L515 physical calibration or historical AnchorD arrays. L515 metric scores need recomputing with the correct decoder; the rank diagnostics are dimensionless.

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

These timings measure the legacy preprocessing, including its incorrect L515 input scale. Correcting units may change fitting and optimization cost. CUDA was synchronized and output materialized before timing ended. Startup includes initialization and cached model loading, excluding interpreter launch and downloads; frame timings exclude scoring, reference-depth loading and output writing. Regenerated masks match preserved masks exactly. The four selected frames are diagnostic observations, not a corrected-unit throughput or real-time benchmark.

### 4.6 ClearGrasp depth comparisons

F, predicted-mask G and reference-mask G each contain all 286 frames with seeds 0 to 4, totalling 4,290 calls. They share recorded inference code, raw inputs, DA3 priors, solver settings, device and random keys. The masks are the published frozen PNGs. All three conditions have full scored-region coverage and identical scoring pixel counts; each of the two simple-method runs contains 2,002 records across seven methods. Integrity review reproduced every numerical analysis CSV without overwriting the run evidence.

| Folder | C MAE (cm) | D, predicted (cm) | F (cm) | G, predicted (cm) | G, reference (cm) |
|---|---:|---:|---:|---:|---:|
| D415 test, 90 frames | 1.71 | 1.37 | 1.30 | 1.40 | 1.40 |
| D435 test, 23 frames | 1.75 | 1.47 | 1.09 | 1.14 | 1.18 |
| D435 validation, 173 frames | 2.80 | 1.90 | 1.90 | 2.98 | 3.04 |

| Folder | Predicted G minus F, 95% interval (cm) | Reference G minus F, 95% interval (cm) |
|---|---|---|
| D415 test | +0.10 [0.07, 0.13] | +0.10 [0.07, 0.13] |
| D435 test | +0.05 [-0.03, 0.15] | +0.09 [-0.02, 0.21] |
| D435 validation | +1.09 [0.91, 1.28] | +1.15 [0.97, 1.32] |

Under the stated frame-independence assumption, predicted-mask G is worse on D415 test and D435 validation; the smaller D435-test comparison is inconclusive. Mean G error does not improve in any folder. Reference masks do not reverse the pattern, suggesting imperfect predicted masks are not the sole explanation. This does not prove causal equivalence between mask types or identify why removing constraints harms optimization.

F has lower mean error than unmasked global C in all three folders. Predicted-mask global D has a different pattern from AnchorD G: D minus F is +0.06 cm [-0.06, 0.18] on D415 test, +0.38 [0.15, 0.60] on D435 test, and approximately +0.00 [-0.14, 0.15] on validation. Thus D is worse on D435 test. The other intervals include zero, which is not an equivalence test. Reference-mask D means are 1.29, 1.17 and 1.77 cm, respectively. Raw sensor-only errors use incomplete pixel support and are not directly comparable to full-coverage outputs.

Pooled post-hoc glass-area thirds show predicted G minus F of +0.16, +0.63 and +1.29 cm from small to large regions. The validation subgroup also has increasing losses across these pooled area bins. However, bin composition differs by folder and object/image content, and D435 test has no observations in the pooled large bin. These associations do not establish that glass size causes the loss. Higher-IoU groups also show losses; mask IoU alone does not predict downstream benefit.

For the 15 empty masks, all 75 seed-level pairs have matching sensor inputs, initialization and priors. Numerical predictions are not exactly identical: maximum MAE difference is 0.00949 cm per call and 0.0020 cm after seed averaging. The archived GPU controls fail their 1-mm per-pixel repeatability criterion on one D435 frame, although control MAE differences remain below 0.00401 cm and the declared 0.01-cm tolerance. These are disclosed limitations, not fully passed GPU controls. The pilot's empty cases remain below the MAE tolerance but do not demonstrate pixel equality.

The average within-frame max-minus-min MAE across seeds is 0.16 cm for F and 0.10 cm for predicted G. Shared keys do not equalize initialization once the valid-pixel pool changes. ClearGrasp here includes D415 and D435, not L515, so it does not replicate the TransCG L515 condition or establish how all sensors with unreliable glass readings behave. Combined test/validation tables are descriptive; the separate folders are the primary reporting units.

## 5. Limitations and remaining commitments

The 13-scene depth pilot is a development set also used for prompt selection, not held-out confirmation. Additional TransCG scenes evaluate segmentation only; depth there remains on hold. Neither dataset proves absence from model pretraining. Independent background accuracy and robotic grasp success are unmeasured.

Reference annotations do not prove every included fixture is transparent. Exclusions can remove useful readings or change AnchorD initialization. Conditional precision, IoU and depth error measure different properties, especially when a sensor is already accurate.

The confirmed L515 unit error is a required correction, not an optional limitation to omit. Unit-corrected depth runs must precede new physical-distance claims or L515 point clouds. Released camera intrinsics have now been retrieved with hashes, but controlled depth exports and calibrated clouds remain pending. Old uncontrolled illustrations are historical. Depth Pro also remains unperformed in the reviewed evidence. ClearGrasp depth is completed for the declared samples, with its separate frame-dependence and GPU-repeatability caveats. Instructor acceptance of reduced submission scope has not been established.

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
| ClearGrasp depth and independent record review | [depth analysis](results/cleargrasp_results/README.md), [review receipt](results/cleargrasp_results/REVIEW.json) |
| Prior and runtime artifacts | [DA3_AND_RUNTIME_RESULTS.md](DA3_AND_RUNTIME_RESULTS.md) |
| Completion status | [PROJECT_STATUS.md](PROJECT_STATUS.md), [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) |
| Confirmed depth-unit error and released calibration | [audit](TRANSCG_DEPTH_UNITS_AUDIT.md), [calibration](calibration/transcg/README.md) |

Mehtab led masks, acquisition, expansion, failure diagnostics and the new prior/timing checks. Rahul led depth-method implementation and controlled depth experiments. Interpretation and report integration are shared.

## 7. Conclusion

Masking harms TransCG D435 under the evaluated conditions, and ClearGrasp AnchorD masking increases mean error in every folder, with its small D435-test contrast inconclusive. Reference masks do not rescue the ClearGrasp pattern. The earlier TransCG L515 claim is provisional following the confirmed unit error and requires corrected experiments. Frozen segmentation can transfer while downstream depth utility remains limited. Correct physical units, controlled seeds, explicit dataset splits and distinct calibration/output interventions are all necessary for interpretation. Unit correction, qualitative exports and the requested comparator remain open before final submission.

## References

[1] Sajjan et al. ClearGrasp: 3D Shape Estimation of Transparent Objects for Manipulation. ICRA, 2020. [Paper](https://arxiv.org/abs/1910.02550).

[2] Fang et al. TransCG: A Large-Scale Real-World Dataset for Transparent Object Depth Completion and a Grasping Baseline. IEEE Robotics and Automation Letters, 2022. [Paper](https://arxiv.org/abs/2202.08471), [dataset](https://graspnet.net/transcg).

[3] Liu et al. Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection. ECCV, 2024. [Paper](https://arxiv.org/abs/2303.05499).

[4] Ravi et al. SAM 2: Segment Anything in Images and Videos. ICLR, 2025. [Paper](https://arxiv.org/abs/2408.00714).

[5] Lin et al. Depth Anything 3: Recovering the Visual Space from Any Views. 2025. [Paper](https://arxiv.org/abs/2511.10647), [Mono model card](https://huggingface.co/depth-anything/DA3MONO-LARGE).

[6] Dorer et al. AnchorD: Metric Grounding of Monocular Depth Using Factor Graphs. 2026. [Paper](https://arxiv.org/abs/2605.02667).

[7] Cheng et al. Rethinking Transparent Object Grasping: Depth Completion with Monocular Depth Estimation and Instance Mask (ReMake). IEEE Robotics and Automation Letters, 2026. [Paper](https://arxiv.org/abs/2508.02507).

[8] Bochkovskii et al. Depth Pro: Sharp Monocular Metric Depth in Less Than a Second. ICLR, 2025. [Paper](https://arxiv.org/abs/2410.02073).

[9] TransCG official implementation, revision 135f9e0ad20592cb40b288c152aff5eda033a765. Camera-specific depth conversion in [data preparation](https://github.com/Galaxies99/TransCG/blob/135f9e0ad20592cb40b288c152aff5eda033a765/utils/data_preparation.py) and [dataset loader](https://github.com/Galaxies99/TransCG/blob/135f9e0ad20592cb40b288c152aff5eda033a765/datasets/transcg.py).
