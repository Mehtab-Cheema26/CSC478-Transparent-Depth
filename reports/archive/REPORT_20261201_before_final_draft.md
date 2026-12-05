# Mask-Aware Metric Depth Grounding for Transparent Objects

Current TransCG findings, reviewed December 1, 2026. Authors: Rahul Gurukiran and Mehtab Cheema. The completed core and remaining proposal commitments are distinguished in [PROJECT_STATUS.md](PROJECT_STATUS.md). All neural models were used pretrained; this project performed no network training or fine-tuning.

## Abstract

Transparent objects can produce missing or background-biased depth measurements. We test whether a text-guided transparent-object mask improves training-free grounding of monocular depth. Grounding DINO and SAM 2.1 supply predicted masks; Depth Anything 3 Mono supplies a relative depth prior. We compare global robust affine alignment, output fusion and AnchorD with and without masked sensor inputs.

On a controlled 152-frame, 13-scene TransCG pilot with five fixed seeds, radius-3 predicted-mask AnchorD raises D435 glass MAE by 1.44 cm [0.77, 2.25] and lowers L515 MAE by 1.55 cm [−2.50, −0.73]. The L515 reference-mask comparison and predicted-versus-reference comparison are both inconclusive. The benefit for the predicted variant therefore does not establish an advantage over reference masks or isolate removal of corrupted glass constraints as its mechanism. A separate frozen segmentation expansion covers 1,036 camera frames across 52 scenes; on the 39 scenes excluded from prompt selection, mean IoU is 34.58% and 20.51% of masks are empty.

## Motivation and research question

Depth sensors may see the surface behind a transparent container or return no measurement. A dense RGB-based prediction can supply geometry, but the relative model's output needs metric grounding and may itself be geometrically wrong. Our question is whether explicitly excluding suspect sensor regions improves grounding beyond robust losses alone, and how the observed result depends on masks and camera stream.

Robotic manipulation motivates this work; no robot or grasp-success benchmark was implemented. “Training-free” means we did not update pretrained network weights in this project, not that the models had never been trained on images containing glass.

## System and methods

Grounding DINO Tiny receives a lowercase text prompt ending in a period. Boxes above the 0.30 score threshold are supplied to SAM 2.1 Small, with text threshold 0.25. SAM returns one mask per box; their union is saved as a binary 1280 × 720 PNG. The selected mask condition uses prompt `glass` and a radius-3 dilation with a 7 × 7 elliptical kernel. Grounding DINO's text-to-region grounding and metric depth grounding are separate operations.

DA3 Mono predicts a depth-like relative prior. In the global method we fit scale and shift, `D_aligned = s D_mono + b`, using a robust Huber loss. Let V be valid sensor pixels and V' = V outside the mask. Changing the fitting set and changing which sensor pixels are retained in the final result are tested separately. AnchorD is an alternative patch-wise affine/factor-graph grounding method; it replaces the simple global fit/fusion branch.

![Global alignment pipeline](results/figures/fig_pipeline.png)

The diagram shows the global branch. For F/G, AnchorD supplies the optimized output. Both branches use the same cached DA3 prior; neither DINO nor SAM predicts depth.

| Label | Fit / optimization input | Output |
|---|---|---|
| A | Raw sensor only | Available valid sensor depth |
| B | Classical inpainting | Filled sensor holes |
| C | Global Huber fit on V | Aligned prior, retaining sensor on V |
| C2 | Same fit as C | Retain sensor only on V' |
| D | Global Huber fit on V' | Retain sensor only on V' |
| E0 | Simplified patch-wise fit on V | Retain sensor only on V' |
| E | Simplified patch-wise fit on V' | Retain sensor only on V' |
| F | Ordinary AnchorD | AnchorD output, no transparent-mask removal |
| G | AnchorD with sensor values inside the mask marked missing | AnchorD output |

C → C2 measures output exclusion; C2 → D measures the additional fit exclusion. E/E0 is our simplified patch-wise method, not AnchorD's factor graph. The legacy global methods filter sensor values to (0.1, 4) m; F/G use the existing AnchorD-runner filter (0, 20) m. Cross-family comparisons include that preprocessing difference. F/G comparisons hold preprocessing fixed apart from the mask.

## Data and evaluation

The pilot contains 152 camera frames from 78 viewpoints across 13 TransCG test scenes: 76 D435 and 76 L515. Prompt comparison used this development subset. The expanded segmentation set contains 1,036 frames from 52 test scenes, including all pilot frames. Its 39 additional scenes contribute 780 frames and are reported separately. They were excluded from our prompt selection; we cannot establish whether they were absent from a foundation model's pretraining corpus.

Segmentation scores are per-frame IoU, precision and recall against released reference masks, averaged with equal frame weight. Empty predictions receive zero precision/recall when the reference is nonempty. Reference masks retain attached tracking fixtures; their optical transparency and contribution to the score deficit remain unresolved. No reference pixels were removed.

Depth metrics use released transparent-object regions with valid reference depth. MAE is the primary outcome; saved records also contain RMSE, REL and δ at 1.05, 1.10 and 1.25, scored-pixel counts and finite-depth coverage. Current F/G/D records have 100% coverage and identical scored-pixel counts on the evaluated frames. This does not establish independent background-depth accuracy: TransCG background reference depth is substantially sensor-derived.

Each pilot F/G frame is averaged over fixed seeds 0–4 before a frame-weighted whole-scene bootstrap (10,000 replicates, seed 0). The resulting 95% intervals concern the 13 sampled scenes conditional on those seeds; seeds are not additional scenes. Per-seed results are shown separately. Secondary comparisons and supplementary subgroups are descriptive, with no multiplicity correction.

## Segmentation results

| Pilot prompt | No-dilation IoU | Radius-3 IoU | Radius-3 precision | Radius-3 recall |
|---|---:|---:|---:|---:|
| Glass | 41.79% | 43.43% | 83.67% | 45.64% |
| Transparent bottle | 35.99% | 37.69% | 85.67% | 39.40% |
| Plastic cup | 34.21% | 35.88% | 88.99% | 37.20% |

Glass dilation increases pilot IoU by 1.64 percentage points and recall by 2.56 points, while precision falls by 2.54 points. It cannot create foreground from an empty prediction. [All six pilot conditions](results/predicted_masks/prompt_dilation_comparison.csv).

| Frozen expanded cohort | Frames / scenes | IoU [95% interval] | Precision | Recall | Empty |
|---|---|---|---:|---:|---:|
| New 39 scenes | 780 / 39 | 34.58% [28.88, 40.62] | 72.82% | 36.16% | 160 |
| All 52 scenes | 1,036 / 52 | 36.65% [31.63, 41.89] | 75.06% | 38.37% | 188 |

![Mask cohort results](reports/figures/expanded_52/cohort_scores.png)

Among the 620 nonempty new-scene predictions, precision is 91.61% but recall remains 45.49%. These conditional scores do not replace complete-cohort results. Omissions are present beyond empty outputs. The 152 pilot masks repeated in the expansion match their originals pixel for pixel. [Expanded analysis](EXPANDED_MASK_RESULTS.md).

## Empty-mask diagnosis

A fixed-setting trace reran all 14 pilot empties plus two nonempty controls. Every final mask reproduced its original exactly. Each empty case had zero retained DINO boxes; its strongest query score was between 0.191323 and 0.298015, below the fixed 0.30 box threshold. SAM was never called for those cases. This explains the observed processing path; the model score is not accuracy or a calibrated probability.

![Detector score cutoff](reports/figures/expanded_52/pilot_detector_scores.png)

![Selected diagnostic overlays](reports/figures/expanded_52/pilot_diagnostic_examples.png)

The two controls produce masks but retain substantial reference-only regions. No retained-box/entirely-empty-SAM outcome occurred in the selected cases. Historical intermediates were unavailable, and the 188 expanded-set empties have not all been traced. Clutter and viewing angle are visible, but neither has been isolated as a cause. [Original traces, images and audit](results/mask_diagnostics/pilot_20261128T212040Z_402198/FINDINGS.md).

## Controlled depth results

The primary F/G study contains all 3,040 planned frame/seed/condition calls, including empty-mask frames. Input hashes, passed-control identities and per-frame keys were checked. The 140 empty-mask G/F comparisons have identical recorded inputs and MAE; per-pixel repeatability was established in the earlier archived GPU controls. Full output arrays were not retained for every pilot call.

| Method | D435 glass MAE (cm) | L515 glass MAE (cm) |
|---|---:|---:|
| C, unmasked global | 1.04 | 20.66 |
| C2, predicted mask used for output | 1.39 | 16.00 |
| D, predicted radius-3 mask | 1.67 | 15.34 |
| D, reference mask | 2.70 | 11.99 |
| F, ordinary AnchorD | 2.39 | 15.07 |
| G, predicted radius-3 mask | 3.83 | 13.53 |
| G, undilated predicted mask | 3.73 | 13.40 |
| G, reference mask | 4.95 | 14.89 |

![Current controlled AnchorD results](results/pilot_supplement/controlled_camera_mae.png)

| Paired contrast (cm; negative favors first) | D435 | L515 |
|---|---|---|
| Predicted radius-3 G − F, primary | +1.44 [0.77, 2.25] | −1.55 [−2.50, −0.73] |
| Reference G − F | +2.55 [1.76, 3.37] | −0.19 [−2.63, 2.68] |
| Predicted radius-3 G − reference G | −1.12 [−1.63, −0.67] | −1.36 [−3.67, 0.42] |
| Predicted radius-0 G − radius-3 G | −0.10 [−0.17, −0.04] | −0.13 [−0.53, 0.26] |
| Predicted radius-3 D − F | −0.72 [−1.13, −0.29] | +0.27 [−1.04, 1.61] |
| Predicted radius-3 D − predicted radius-3 G | −2.16 [−2.77, −1.60] | +1.82 [0.46, 3.22] |

All five seed-average primary differences agree in sign. Radius-3 G improves 10/13 L515 scene means and 46/76 frame seed averages; corresponding D435 counts are 0/13 and 7/76. Individual frame results can vary substantially across seeds. [All per-seed values and coverage](results/anchord_pilot_v1/analysis.md).

![Primary differences by seed](results/pilot_supplement/primary_seed_differences.png)

With predicted masks, D versus C lowers L515 error by 5.31 cm [3.37, 7.49] and raises D435 error by 0.63 cm [0.37, 0.94]. The L515 reduction is 25.7% relative to C. Most of the mean change is output exclusion: C2 lowers it to 16.00 cm, and excluding masked pixels from the fit further lowers it to 15.34 cm. This is a different comparison from the 1.55 cm AnchorD result.

Reference-mask D evaluates the metric-grounded monocular prediction inside the reference region, because those pixels retain no sensor depth. It provides evidence about the grounded prior, but does not isolate intrinsic monocular geometry error from alignment error.

## Mask size, other metrics and runtime

The [supplement](results/pilot_supplement/README.md) reports all saved metrics and AnchorD call times. Its mask-area groups are post-hoc descriptive summaries using common tertile cutoffs from 152 unique reference-mask areas, not separately selected cutoffs per method.

| Reference-area group | D435 frames / mean G−F (cm) | L515 frames / mean G−F (cm) |
|---|---|---|
| Small | 20 / +0.80 | 31 / −1.02 |
| Medium | 19 / +1.08 | 31 / −2.54 |
| Large | 37 / +1.97 | 14 / −0.51 |

These groups contain different numbers of scenes and frames; they do not establish an area-driven cause. [Group counts and pointwise intervals](results/pilot_supplement/mask_area_contrasts.csv).

The pilot's measured AnchorD-call mean is 15.76 s and median 14.83 s, totaling 13.31 hours of calls. These figures include the first call but exclude segmentation, DA3 inference, acquisition and process loading. They are not end-to-end latency or a real-time guarantee.

The earlier oracle erosion/dilation study remains useful for A–E. Its uncontrolled F/G perturbation results cannot establish AnchorD sensitivity to eroded or dilated reference masks; the new pilot did not rerun all those conditions. [Historical mask-edge table](results/lab/mask_study/mask_study.md).

## Reproducibility and interpretation

The harness resets AnchorD's actual JAX key for each frame and seed, with no method dependence. F continues to sample from its full valid-pixel pool. A changed pool in G can change the sampled points and starting estimate even with a matching key. Therefore, the comparison measures the complete mask-aware variant and does not isolate removing corrupted sensor constraints from initialization effects or other excluded regions.

Deterministic XLA flags were needed on the tested RTX 4080 to pass fresh-process, order and resume controls. The passing GPU checks, source identities, frozen input hashes and recorded environment are archived. No cross-device bitwise-repeatability claim is made.

The original D CSVs were reproduced on the lab from pilot-matching input files on 152/152 frames per condition. The oracle CSV predates mask columns; its narrowly scoped exception checks reproduced MAE, scored-pixel count, coverage and reference-mask area. The post-run/pre-analysis amendment and protocol-record timing are explicitly disclosed; this was not a fully preregistered experiment. The check establishes reproduction of recorded statistics, not identity of unavailable historical depth maps. [Protocol](controls/anchord_pilot_v1/PROTOCOL.md), [D provenance](results/anchord_pilot_v1/d_provenance.json).

The L515 predicted-mask variant improves this pilot's mean error. The oracle G−F interval and the direct predicted-versus-oracle interval both include zero, so neither superiority over reference masks nor the specific reason for the gain is established. An inconclusive interval is not proof of no effect. There is no single best method across both camera streams. The 39 new scenes have segmentation results only; cross-dataset depth generalization and independent background preservation have not been measured.

## Remaining proposal work

The original proposal explicitly includes ClearGrasp real-test evaluation and calibrated point-cloud illustrations. Those outputs are absent. Current controlled qualitative depth arrays also need a short selected-frame export; the historical oracle figure contains uncontrolled F/G panels and is not a current controlled example. Startup-inclusive pipeline timing and any standalone relative-geometry test remain to be defined. SprayD, additional mono models and broad depth expansion are optional extensions. See [the complete status table](PROJECT_STATUS.md) and [lab reproduction/export instructions](REPRODUCING.md).

## Sources and archived evidence

- [TransCG dataset](https://graspnet.net/transcg), Hongjie Fang, Hao-Shu Fang, Sheng Xu and Cewu Lu. Scene photographs and released masks retain their source attribution.
- [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny), pretrained text-guided detection.
- [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-small), pretrained promptable segmentation.
- [DA3 Mono](https://huggingface.co/depth-anything/DA3MONO-LARGE), pretrained relative monocular depth.
- [AnchorD](https://github.com/robot-learning-freiburg/AnchorD/tree/040d835d9b2e78e6778cb71d90ec3d296033874c), metric grounding by factor-graph optimization.
- [Current controlled records](results/anchord_pilot_v1/README.md), [mask traces](MASK_DIAGNOSTICS.md), [CPU verification](REPRODUCING.md).
- [Previous report snapshot](reports/archive/REPORT_before_integration.md). Its uncontrolled F/G figures and conclusions are historical; source CSVs and figures have not been altered.
