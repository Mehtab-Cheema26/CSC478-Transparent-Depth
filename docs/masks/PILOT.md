# TransCG pilot masks

Run commands from the repository root. Results are already recorded; these instructions describe reproduction.

## Pilot results

Grounding DINO Tiny and SAM 2.1 Small produced masks for all 152 manifest frames using each of three text prompts. Every prompt was evaluated with zero dilation and with a fixed three-pixel dilation. Glass achieved the highest observed mean IoU and recall in both settings. Its dilated scores are 43.43 percent IoU, 83.67 percent precision, and 45.64 percent recall. Visual review found entire missed objects, empty predictions, and incomplete coverage. The working folder for pilot depth experiments is `masks/gdino_sam2_glass_dilate3/`.

### Evaluation scope

This is the inherited 152-frame comparison subset specified in the README. It covers 78 viewpoints across 13 TransCG test scenes, with six sampled viewpoints per scene and 76 available images per camera. The sampling code uses a fixed seed and selects from test scenes available in the downloaded archives. Statistical sufficiency and representativeness across the full benchmark have yet to be established. [Sampling code](../../code/01_make_manifest.py).

This report retains the pilot mask experiment. The expanded study evaluates 1,036 frames across 52 test scenes with frozen settings and separate outputs; read [the expansion study](EXPANSION.md). The original manifest remains the matched depth pilot. Controlled depth comparisons, ClearGrasp and corrected qualitative illustrations are complete; see [current findings](../FINDINGS.md).

### Method and evaluation

Grounding DINO receives the RGB image and a lowercase text prompt ending in a period. Detections pass a box-confidence threshold of 0.30 and a text threshold of 0.25. SAM 2 receives the detected boxes and generates one mask per box using `multimask_output=False`. The final binary mask is the union of these masks. An empty result is saved as an all-black PNG.

The checkpoints are `IDEA-Research/grounding-dino-tiny` and `facebook/sam2.1-hiera-small`. Inference used an RTX 4080, Python 3.12.16, PyTorch 2.8.0+cu126, torchvision 0.23.0+cu126, and Transformers 4.57.1. The pretrained weights were used for inference. The model families and checkpoint usage are documented on their publisher pages. [Grounding DINO checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny), [SAM 2.1 checkpoint](https://huggingface.co/facebook/sam2.1-hiera-small).

The recorded checkpoint revisions are `a2bb814dd30d776dcf7e30523b00659f4f141c71` for Grounding DINO and `ee5bba1d82bb8749febdf90f45e84b687142ba03` for SAM 2. [Recorded model versions](../../masks/gdino_sam2_glass_dilate3/versions.json).

Each prompt was evaluated on the same preserved manifest of 152 frames from 13 TransCG test scenes, comprising 76 D435 and 76 L515 images. Masks are single-channel, 1280 by 720 PNGs named `<scene>_<idx>_<cam>.png`. All baseline runs use zero dilation. The corresponding reference mask is `depth<cam>-gt-mask.png`, with nonzero pixels defining the reference region.

For each frame, true positives are pixels present in both predicted and reference masks. False positives are predicted pixels outside the reference, and false negatives are reference pixels omitted from the prediction. Precision is TP divided by TP plus FP, recall is TP divided by TP plus FN, and IoU is TP divided by TP plus FP plus FN. Each reported score is the arithmetic mean of the per-frame scores, giving every frame equal weight. Empty predictions receive zero precision and recall when the reference contains glass. The implemented IoU convention is one when both masks are empty. [Scoring implementation](../../code/maskio.py), [Inference and averaging implementation](../../code/11_predict_masks.py).

All six per-frame CSVs contain exactly the 152 manifest keys, with no duplicates. Recalculation from the CSVs reproduces the reported means. All 912 saved masks pass the binary-value, single-channel, full-resolution, and stored pixel-count checks. All 456 dilated masks exactly match dilation of the corresponding saved original predictions. The manifest SHA-256 is `8687675134654ca5c203c0d8efea350b0d9e343acce75e0567fde66fbb162bcd`. [Validation receipt](../../results/predicted_masks/final_mask_validation.json).

### Prompt comparison

All scores in this table are percentages. A prompt marked +3 px uses the shared three-pixel dilation radius.

| Prompt | Camera | IoU | Precision | Recall |
| --- | --- | --- | --- | --- |
| glass | D435 | 46.60 | 88.51 | 48.40 |
| glass | L515 | 36.99 | 83.90 | 37.77 |
| glass | Overall | 41.79 | 86.21 | 43.08 |
| glass +3 px | D435 | 48.21 | 85.82 | 51.16 |
| glass +3 px | L515 | 38.66 | 81.52 | 40.13 |
| glass +3 px | Overall | 43.43 | 83.67 | 45.64 |
| transparent bottle | D435 | 39.91 | 87.40 | 41.28 |
| transparent bottle | L515 | 32.07 | 88.58 | 32.81 |
| transparent bottle | Overall | 35.99 | 87.99 | 37.04 |
| transparent bottle +3 px | D435 | 41.74 | 85.28 | 43.89 |
| transparent bottle +3 px | L515 | 33.64 | 86.07 | 34.92 |
| transparent bottle +3 px | Overall | 37.69 | 85.67 | 39.40 |
| plastic cup | D435 | 36.89 | 90.25 | 38.06 |
| plastic cup | L515 | 31.53 | 92.51 | 31.97 |
| plastic cup | Overall | 34.21 | 91.38 | 35.01 |
| plastic cup +3 px | D435 | 38.57 | 88.00 | 40.36 |
| plastic cup +3 px | L515 | 33.19 | 89.98 | 34.05 |
| plastic cup +3 px | Overall | 35.88 | 88.99 | 37.20 |

![Overall prompt scores with zero and three-pixel dilation](../../results/predicted_masks/prompt_dilation_comparison.png)

Glass has the highest observed mean IoU and recall on both cameras in both dilation settings. Plastic cup has the highest overall mean precision in both settings. All six conditions have overall mean recall below 50 percent. These are exploratory comparisons on the pilot subset. Glass is the working baseline for the next experiment. [Complete comparison CSV](../../results/predicted_masks/prompt_dilation_comparison.csv).

The glass condition has a mean recall of 43.08 percent, corresponding to an average missed reference fraction of 56.92 percent per frame. Its 138 nonempty masks have mean precision 94.95 percent and recall 47.46 percent, showing that limited coverage also occurs in frames with a prediction. Mean glass IoU varies substantially by scene, from 11.50 percent in scene 91 to 78.19 percent in scene 48. [Per-scene results](../../results/predicted_masks/per_scene_comparison.csv).

For dilated glass, approximate 95 percent scene-bootstrap intervals are 33.72 to 53.27 percent for IoU, 76.71 to 89.55 percent for precision, and 35.33 to 56.10 percent for recall. The existing implementation resamples whole scenes using 10,000 replicates and seed zero. These intervals describe uncertainty under resampling the current 13 scenes. Broader coverage and generalization remain to be assessed. [Bootstrap implementation](../../code/stats.py), [Pilot intervals](../../results/predicted_masks/pilot_scene_intervals.csv).

### Failure analysis

| Prompt | Empty masks | Nonempty masks with zero overlap | Frames with IoU below 0.25 |
| --- | --- | --- | --- |
| glass | 14 of 152 | 0 | 42 |
| transparent bottle | 3 of 152 | 7 | 63 |
| plastic cup | 2 of 152 | 2 | 61 |

The glass condition has four empty D435 masks and ten empty L515 masks. A later [fixed-setting trace](DIAGNOSTICS.md) reproduced all 14 pilot empties and found zero retained DINO boxes in every one, so SAM was never called. Historical intermediates were not saved. [Failure counts](../../results/predicted_masks/failure_counts.csv).

Manual inspection covered the six saved glass failures, six additional failure examples from the narrower prompts, and the two initial glass test frames. In the overlays, red represents the prediction, green represents the reference, and yellow represents their overlap. The saved failure examples are selected by low IoU and describe difficult cases.

| Example | Prompt | Observation |
| --- | --- | --- |
| 41 107 L515 | glass | Bottles and a cup-like object are visible in the reference region, while the prediction is empty. |
| 45 220 D435 | glass | Several visible containers are missed together, producing an empty prediction. |
| 91 120 L515 | glass | Containers in a cluttered scene are missed together, producing an empty prediction. |
| 41 216 D435 | glass | The central bottle and right container overlap the prediction, while the left bottle remains largely green. |
| 41 216 L515 | glass | The right container has substantial overlap, while the two bottles remain largely green. |
| 97 215 D435 | transparent bottle | The prediction contains 43,132 pixels and has zero overlap with the reference objects. |
| 91 120 L515 | plastic cup | A non-reference cup-like region is predicted, with 10,071 predicted pixels and zero overlap. |
| 91 217 L515 | plastic cup | Part of one container is covered while other large reference regions remain green. Recall is 7.65 percent. |

The two initial test overlays show object-level omissions alongside local boundary disagreement. The reference masks also include the dotted attached markers visible in these examples. Those reference pixels contribute to the reported coverage measurements. [D435 example](../../results/predicted_masks/gdino_sam2_glass/first_2/failure_41_216_1.jpg), [L515 example](../../results/predicted_masks/gdino_sam2_glass/first_2/failure_41_216_2.jpg).

### Fixed dilation and depth evaluation

The final mask condition uses the glass prompt with a fixed dilation radius of three pixels, implemented with a 7 by 7 elliptical kernel. This radius was chosen as an implementation of the requested small shared dilation. The same resulting masks are supplied to every mask-aware depth method.

| Condition | Camera | IoU | Precision | Recall |
| --- | --- | --- | --- | --- |
| Undilated glass | D435 | 46.60 | 88.51 | 48.40 |
| Dilated glass | D435 | 48.21 | 85.82 | 51.16 |
| Undilated glass | L515 | 36.99 | 83.90 | 37.77 |
| Dilated glass | L515 | 38.66 | 81.52 | 40.13 |
| Undilated glass | Overall | 41.79 | 86.21 | 43.08 |
| Dilated glass | Overall | 43.43 | 83.67 | 45.64 |

All table scores are percentages. Overall IoU increased by 1.64 percentage points and recall by 2.56 points, while precision decreased by 2.54 points. These are observed changes on the current subset. Confidence intervals for these changes have yet to be computed. [Dilation comparison CSV](../../results/predicted_masks/dilation_comparison.csv).

The same operation increased overall mean IoU by 1.70 percentage points for transparent bottle and 1.67 points for plastic cup. Their recalls increased by 2.36 and 2.19 points, while precision fell by 2.32 and 2.39 points. The comparison applies identical postprocessing to all three prompts. [Complete comparison CSV](../../results/predicted_masks/prompt_dilation_comparison.csv).

Although the commands regenerated predictions, direct pixel-by-pixel comparison confirmed exact dilation for all 456 masks across the three prompts. Glass has fourteen empty masks, comprising four D435 and ten L515 frames. The other dilated conditions have three empty masks for transparent bottle and two for plastic cup. Reference masks continue to define the evaluation target. [Validation receipt](../../results/predicted_masks/final_mask_validation.json), [Dilated failure counts](../../results/predicted_masks/dilated_failure_counts.csv).

The predicted-mask A–E experiments and controlled five-seed AnchorD pilot are complete. Read [REPORT.md](../FINDINGS.md) and [ANCHORD_CONTROLS.md](../controls/ANCHORD.md) for camera-specific outcomes. The original workflow below is historical: borrowing an old F baseline does not control F/G random initialization.

After the depth environment is ready, the existing runner can be called from `code/` with the final masks.

```bash
python 05_run_all_da3.py --device cuda --mask-dir ../masks/gdino_sam2_glass_dilate3 --skip-f --out all_gdino_sam2_glass_dilate3
```

### Result files

The summaries, per-frame CSVs, configurations, selected overlays, tables, figures, bootstrap intervals, and validation receipt are committed under `results/predicted_masks/`. Logs are saved locally and follow the existing `*.log` ignore rule. Mask PNGs are saved on the lab machine and committed under the three `masks/gdino_sam2_<prompt>/` folders and the corresponding `_dilate3/` folders. Each of the six directories contains 152 masks plus configuration and model-version metadata.

Logged generation times typically round to 0.2 seconds per frame. These timings exclude initial model loading and describe this observed run on the RTX 4080.

## Preservation and depth controls

Current physical-depth conclusions use the [corrected L515 results](../../results/transcg_metric_l515_v1/README.md) and [current report](../FINDINGS.md). Historical depth comparisons below document the original control setup; the old L515 centimetre values are superseded.

Mask generation and evaluation are complete. The 152-frame pilot masks and the 1,036-frame expansion remain fixed. These controls identify existing empty predictions for controlled AnchorD checks. They do not regenerate masks, change settings or launch depth inference.

### Current depth review status

The team received `predicted_results.zip` containing complete 152-frame predicted-mask depth runs for `gdino_sam2_glass` and `gdino_sam2_glass_dilate3`. Each run contains 1,216 rows for A, B, C, C2, D, E0, E and G, at full resolution with `skip_f=true`. The comparison tables reuse F from the older oracle run. The received mask scores and areas match the committed predictions; A, B and C match the earlier baseline.

On L515, the primary dilated-mask D run has mean absolute error 15.34 cm compared with 20.66 cm for C. D has lower scene-average error in all 13 pilot scenes. On D435, D is worse than C: 1.67 cm versus 1.04 cm. These A–E comparisons are unaffected by the reported AnchorD initialization issue.

The [controlled five-seed pilot](../../results/anchord_pilot_v1/analysis.md) is complete and supersedes matching single-run F/G conditions. The original uncontrolled observations, including older mask-edge runs, cannot support causal masking conclusions. Current controlled D-versus-F comparisons use a fresh controlled F, and the old D files were reproduced against the pilot's inputs before use. [Current interpretation](../FINDINGS.md).

The source ZIP SHA-256 is `ad13bfee0f0d71b459a010aa6fa5bd785a5b645c748aae45978f607bb29e4373`. The received files are published under [results/lab_predicted/](../../results/lab_predicted), with originals preserved separately and D provenance in [the controlled pilot](../../results/anchord_pilot_v1/d_provenance.json).

### Control artifacts

| File | Purpose |
|---|---|
| [Empty frames](../../controls/pilot_masks/empty_frames.json) | All 14 pilot frame keys with empty predictions at both dilation settings |
| [Empty case details](../../controls/pilot_masks/empty_cases.csv) | Camera, original manifest position, mask paths and hashes, dataset-relative paths and previous F/G errors |
| [Four smoke frames](../../controls/pilot_masks/smoke_frames.json) | One empty case per camera plus the original paired nonempty pilot example |
| [Preservation inventory](../../controls/pilot_masks/mask_preservation.json) | Fingerprints of all 1,948 saved mask PNGs, their metadata and the frozen manifests/protocol |
| [Control receipt](../../controls/pilot_masks/receipt.json) | Settings, source archive identity, counts and fingerprints of the control artifacts |
| [CPU verifier](../../code/18_verify_masks.py) | Checks preserved files and control-case classification without loading models |

The inventory covers 912 pilot masks across six conditions and 1,036 expansion masks. JSON fingerprints use canonical JSON to tolerate Git's platform line-ending conversion. PNG fingerprints use the exact file bytes. The verifier checks coverage within those seven protected mask folders; unrelated experiment folders can coexist. The existing expansion protocol continues to verify the original pilot results and masks.

The working primary masks remain `masks/gdino_sam2_glass_dilate3/`. `masks/gdino_sam2_glass/` is the undilated secondary set. The prompt is glass, dilation radius 3, box threshold 0.30 and text threshold 0.25, using the recorded original model revisions. Do not replace `manifest.json` or retune settings using the 39 new scenes.

### Verify the mask artifacts

After activating the existing compatible environment, run from this branch's project root:

```bash
python code/18_verify_masks.py
```

This is a CPU file check. It requires the already used OpenCV and NumPy packages but does not load DINO, SAM, DA3 or AnchorD, download data or use the GPU. It stops on changed fingerprints, wrong frame coverage, missing files or a control mask that is not empty as recorded.

The case JSON files are inputs for the implemented controlled runner. The older `05_run_all_da3.py` reads the original `manifest.json` and does not control AnchorD's key. Use the controlled entry points described in [AnchorD controls](../controls/ANCHORD.md), preserving the original manifest.

Dataset paths in the CSV are relative to the directory containing `sceneN/` folders. Resolve them against the existing pilot dataset directory or `data_expansion_52/transcg/` on the lab machine. Raw dataset files are outside Git; no extra download is required on the machine with the verified subsets.

### Historical empty-mask observations and resolved controls

All 14 cases have zero predicted foreground and a positive reference foreground area. They comprise four D435 and ten L515 frames. Both mask variants are empty for every listed case. A later [fixed-setting diagnostic rerun](DIAGNOSTICS.md) found no retained DINO boxes in all 14, with strongest query scores below 0.30; SAM was never called. All final masks reproduced exactly. Historical intermediates were not saved, and this pilot diagnosis does not establish the path for every expanded-set empty or fix the separate AnchorD initialization issue.

The original uncontrolled results had an absolute F/G MAE gap of up to 3.8941 cm on L515 empty-mask cases under the historical depth decoding. That discrepancy motivated the now-completed explicit-key, empty-mask, call-order and resume checks. The [corrected L515 pilot](../../results/transcg_metric_l515_v1/README.md) passed all 100 predicted-mask empty controls. This historical discrepancy is not a current corrected-unit accuracy result.

The two mask runs' G errors on these empty cases differ by at most 0.0035 cm, approximately 0.035 mm. That small variation is distinct from the large F/G discrepancy and does not by itself establish a substantial cross-condition randomization effect. In all 14 empty cases the simpler methods satisfy C = C2 = D and E0 = E to numerical precision.

The two selected empty smoke cases are chosen to reproduce the largest observed discrepancy for each camera. They are diagnostic examples, not an unbiased performance sample. The nonempty smoke cases are scene 41, viewpoint 216, from both cameras.

### Control checks implemented and passed

The checklist below records the implemented design. Passing full-resolution GPU checks and completed repeated-seed results are in [ANCHORD_CONTROLS.md](../controls/ANCHORD.md). It is methodological context, not an unfinished task list.

The implemented control checks were:

1. Record the installed AnchorD revision, software versions, solver settings, mask/manifest fingerprints and DA3 cache identity. Reuse the existing cached DA3 predictions and fixed scoring region.
2. Assign explicit random keys from frame identity, camera and repeat seed. Reset the solver's actual internal random state for each method call. Seeding NumPy once does not control a separate JAX random generator.
3. Compare F and G on the empty cases with identical input arrays and matched keys. Check complete predicted-depth arrays and metrics within a declared numerical tolerance, rather than relying on rounded MAE alone.
4. Repeat the checks with method order reversed, frame order changed and a simulated stop/resume. A frame's result should not depend on unrelated earlier calls.
5. Use the nonempty cases to check repeatability and order/resume behavior while exercising a real mask change. F and G are not expected to agree when their sensor inputs differ.
6. Check timing, then agree and freeze the repeated-seed list and complete 152-frame comparison conditions. Compute a fresh controlled F baseline for each frame/seed instead of borrowing the old untagged F run.

Matching random keys on different valid-pixel pools can produce different starting estimates. An exact shared-initialization ablation is a separate design choice. Do not make the ordinary F baseline depend on the predicted mask without explicitly documenting it as a modified baseline.

Report paired frame/seed differences, variation across seeds and uncertainty over scenes. Repeating one frame across seeds does not create additional independent scenes. Controlled oracle-mask G runs are needed when revisiting the old oracle AnchorD claims; the predicted radius-3 condition remains primary and radius 0 remains secondary.

Depth evaluation on the 39 new scenes stays on hold pending a new agreed scope and protocol; the pilot controls and repeated-seed run are complete. Mask evaluation on those scenes and pilot empty-mask diagnosis are complete and frozen. Cross-dataset results, corrected timing and qualitative illustrations are summarized in [current findings](../FINDINGS.md).
