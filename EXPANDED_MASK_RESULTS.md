# Transparent object masks across 52 scenes

The frozen glass-prompt pipeline completed evaluation on 1,036 camera frames from all 52 TransCG test scenes. On the 39 scenes excluded from pilot prompt selection, mean IoU is 34.58% [28.88, 40.62], precision is 72.82%, and recall is 36.16%. One in five new-scene predictions is empty. Coverage remains limited even among nonempty predictions.

The 39-scene result is the primary estimate for scenes excluded from prompt selection. The all-52 summary also includes the 13 pilot scenes. The original 152-frame development result is retained separately.

## Cohort results

Means are arithmetic averages of per-frame scores. Brackets show approximate 95% whole-scene bootstrap intervals, 10,000 replicates and seed 0. Empty predictions receive zero precision and recall. All reference masks in this run have nonzero foreground.

| Cohort | Camera | Frames | Scenes | IoU and 95% CI | Precision | Recall | Empty |
|---|---|---:|---:|---|---:|---:|---:|
| new_39 | D435 | 390 | 39 | 39.80% [32.87, 46.90] | 77.28% | 41.82% | 57 |
| new_39 | L515 | 390 | 39 | 29.35% [24.10, 35.06] | 68.36% | 30.50% | 103 |
| new_39 | overall | 780 | 39 | 34.58% [28.88, 40.62] | 72.82% | 36.16% | 160 |
| all_52 | D435 | 518 | 52 | 41.89% [36.01, 48.02] | 79.19% | 44.09% | 65 |
| all_52 | L515 | 518 | 52 | 31.41% [26.70, 36.44] | 70.94% | 32.65% | 123 |
| all_52 | overall | 1036 | 52 | 36.65% [31.63, 41.89] | 75.06% | 38.37% | 188 |

![Pilot and expanded mean scores with scene intervals](reports/figures/expanded_52/cohort_scores.png)

The pilot mean IoU was 43.43%. Its scenes were used in prompt selection, so the displayed cohort differences are descriptive. The all-52 result is not an independent validation set. Ten viewpoints per scene is a practical coverage design, rather than a power calculation for downstream depth differences.

## Empty masks and incomplete coverage

On the 39 new scenes, 160 of 780 masks are empty (20.51%). The counts are 57/390 for D435 (14.62%) and 103/390 for L515 (26.41%). Of the 620 nonempty masks, one has zero overlap with its reference. Overall, 300/780 new-scene frames have IoU below 0.25.

Among the 620 nonempty new-scene predictions, mean IoU is 43.50%, precision is 91.61%, and recall is 45.49%. These conditional scores describe a selected subset and do not replace the complete-cohort results. They show that omissions persist when a mask is produced.

![Empty prediction rates and scores conditional on nonempty predictions](reports/figures/expanded_52/failure_diagnostics.png)

The original saved final masks did not retain the intermediate detector boxes or individual SAM masks. A later fixed-setting rerun traced all 14 known pilot empties and two nonempty controls, as described below. The 188 expanded-set empties have not all been traced; the cohort scores alone do not identify their internal causes.

## Pilot empty-mask diagnosis

The 16-frame diagnostic reproduced every saved final mask exactly. All 14 pilot empties (four D435, ten L515) had zero retained DINO boxes, so SAM was never called. Their strongest raw query scores ranged from **0.191323 to 0.298015**, all below the fixed **0.30 box threshold**. The pinned processor accepts a candidate only when its maximum sigmoid token score is greater than the box threshold, before extracting text labels. This model score is not accuracy, IoU or a calibrated probability.

![Strongest query scores for all 16 diagnostic frames](reports/figures/expanded_52/pilot_detector_scores.png)

The two nonempty controls retained three and one boxes and produced 63,673 and 34,104 final foreground pixels. Their recalls remained 49.59% and 42.95%, so producing a mask does not establish complete coverage. There was no observed retained-box/entirely-empty-SAM outcome in these selected pilot cases.

![Pilot diagnostic overlays with two empties and two nonempty controls](reports/figures/expanded_52/pilot_diagnostic_examples.png)

These observations concern the current rerun; historical intermediate outputs are unavailable. They explain the pilot no-box path, not why the model assigned low scores, whether lowering a threshold would improve accuracy, or the path for every expanded-set empty. Clutter and oblique views are visible but have not been isolated as causal factors. The prompt, thresholds, dilation and reference masks remain fixed.

The [diagnostic findings and evidence](results/mask_diagnostics/pilot_20261128T212040Z_402198/FINDINGS.md) include all 120 original trace files, SHA-256 inventory, detector scores and an independent CPU audit. That audit checked case/run/CSV consistency, per-box unions, dilation and final-mask equality. All 1,948 preserved mask PNGs and frozen configurations passed the lab preservation checks before and after inference. See [MASK_DIAGNOSTICS.md](MASK_DIAGNOSTICS.md) for reproduction details.

## Camera comparison

An exploratory paired comparison matches D435 and L515 at each available scene/viewpoint. Across 390 paired viewpoints in the 39 new scenes, mean D435 minus L515 IoU is 10.46 percentage points, with an approximate scene-bootstrap interval of [5.94, 15.16]. Across all 52 scenes there are 516 complete pairs and four single-camera viewpoints. Camera, viewpoint and capture appearance vary together, so this comparison does not isolate a hardware cause. See [paired camera differences](results/expanded_52/paired_camera_differences.csv).

## Visual review

Green denotes reference-only regions, yellow overlap, and red prediction-only regions. Review covered the two initial scene-5 examples and all six saved lowest-IoU overlays. The six lowest-IoU overlays are tied at zero and all happen to be L515 images. They are selected failure illustrations and cannot establish the camera failure rates by themselves.

![Scene 5 viewpoint 0 D435](results/predicted_masks/expanded_52_glass_dilate3/first_2/failure_5_0_1.jpg)

Scene 5, viewpoint 0, D435. IoU 42.56%, precision 97.79%, recall 42.98%. The left bowl-like region has substantial overlap, while the central cylindrical reference region and attached strips remain largely green.

![Scene 5 viewpoint 0 L515](results/predicted_masks/expanded_52_glass_dilate3/first_2/failure_5_0_2.jpg)

The paired L515 view has IoU 9.87%, precision 79.26%, recall 10.13%. Coverage of the bowl-like reference region is much smaller, while the central cylindrical region remains green. These are two views of one scene, not a causal camera experiment.

![Scene 8 viewpoint 32 L515](results/predicted_masks/expanded_52_glass_dilate3/failure_8_32_2.jpg)

Scene 8, viewpoint 32, L515. Three bottle-shaped reference regions and their dotted attachments remain green. The saved prediction is empty, with zero IoU and recall. This is an entire-output omission, rather than boundary disagreement alone.

![Scene 11 viewpoint 0 L515](results/predicted_masks/expanded_52_glass_dilate3/failure_11_0_2.jpg)

Scene 11, viewpoint 0, L515. Utensil-shaped and circular mesh-like reference regions remain green with an empty prediction. Their appearance warrants checking how the glass prompt relates to the range of reference object categories. This image does not establish their material composition or the cause of the missed output.

## Preservation and validation

All 1,036 saved masks were decoded and checked for exact manifest coverage, single-channel uint8 format, dimensions 1280 by 720, binary values 0/255 and agreement with recorded predicted-pixel counts. Stored recall and reference areas imply integer true-positive counts that reproduce precision and IoU. Every published group mean and bootstrap interval was independently recalculated from the per-frame CSV.

All 152 repeated pilot predictions match the original glass-plus-dilation masks pixel for pixel. The 1,023 protected original pilot artifacts still match their frozen fingerprints. Model IDs, checkpoint revisions and settings agree with the protocol. The original pilot manifest, masks and results are unchanged.

The acquisition receipt lists all 4,145 selected original files. The raw RGB/reference PNGs remain on the lab machine and were absent from the copied review bundle. Local review therefore verifies mask pixels and recorded score arithmetic, while direct pixelwise overlap against raw reference files remains covered by the lab evaluation rather than an independent local recomputation. [Validation receipt](results/expanded_52/validation.json).

## Frozen configuration and handoff

Prompt glass; dilation radius 3 pixels using a 7 by 7 elliptical kernel; box threshold 0.30; text threshold 0.25. The detector is IDEA-Research/grounding-dino-tiny and the segmenter is facebook/sam2.1-hiera-small. Both use the original pilot checkpoint revisions, recorded in the [protocol](manifests/transcg_52_protocol.json) and [model versions](masks/expanded_52_glass_dilate3/versions.json).

Released reference masks retain the dotted tracking attachments. Their optical transparency and contribution to the score deficit remain unresolved. No reference region was removed or relabeled. See [marker audit](MARKER_AUDIT.md).

The expansion mask evaluation and pilot empty-mask diagnosis are complete. Person B supplied both 152-frame predicted-mask depth runs in `predicted_results.zip`. With primary radius-3 masks, D versus C reduces L515 glass MAE from 20.66 to 15.34 cm; D has lower scene-average error in all 13 pilot scenes. On D435, D is worse: 1.67 versus 1.04 cm. These global A–E comparisons are unaffected by the AnchorD initialization issue.

**All F/G-involving comparisons remain provisional**, including earlier oracle comparisons and comparisons between G mask conditions. The earlier AnchorD calls received different random starting estimates. On L515 empty-mask cases, where masking changes no inputs, F/G MAE differed by up to 3.8941 cm. Await controlled per-frame/per-seed, empty-input, call-order and resume checks followed by the agreed repeated-seed pilot. See [PILOT_MASK_CONTROLS.md](PILOT_MASK_CONTROLS.md) for the review and control checklist. Keep depth on the 39 new scenes on hold and retain the fixed mask configuration.

Useful artifacts include [all per-frame scores](results/predicted_masks/expanded_52_glass_dilate3/per_frame.csv), [all metric intervals](results/expanded_52/mask_quality.csv), [failure counts](results/expanded_52/failure_counts.csv), [per-scene scores](results/expanded_52/per_scene.csv), and the [lab procedure](EXPANSION_PLAN.md). The original pilot report remains available separately.

Scene photographs and released reference masks are from [TransCG](https://graspnet.net/transcg), by Hongjie Fang, Hao-Shu Fang, Sheng Xu and Cewu Lu. Overlays and charts were produced by the project evaluation scripts.
