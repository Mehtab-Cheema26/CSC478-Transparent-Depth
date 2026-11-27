# Predicted glass mask pipeline and results

Grounding DINO Tiny and SAM 2.1 Small produced masks for all 152 manifest frames using each of three text prompts. The glass prompt achieved the highest undilated mean IoU, 41.8 percent, and mean recall, 43.1 percent. A fixed three-pixel dilation increased these scores to 43.4 and 45.6 percent, with precision decreasing from 86.2 to 83.7 percent. Visual review found entire missed reference objects, empty final masks, and incomplete coverage within scenes. The final mask folder for the depth experiments is `masks/gdino_sam2_glass_dilate3/`.

## Method and evaluation

Grounding DINO receives the RGB image and a lowercase text prompt ending in a period. Detections pass a box-confidence threshold of 0.30 and a text threshold of 0.25. SAM 2 receives the detected boxes and generates one mask per box using `multimask_output=False`. The final binary mask is the union of these masks. An empty result is saved as an all-black PNG.

The checkpoints are `IDEA-Research/grounding-dino-tiny` and `facebook/sam2.1-hiera-small`. Inference used an RTX 4080, Python 3.12.16, PyTorch 2.8.0+cu126, torchvision 0.23.0+cu126, and Transformers 4.57.1. The pretrained weights were used for inference. The model families and checkpoint usage are documented on their publisher pages. [Grounding DINO checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny), [SAM 2.1 checkpoint](https://huggingface.co/facebook/sam2.1-hiera-small).

The recorded checkpoint revisions are `a2bb814dd30d776dcf7e30523b00659f4f141c71` for Grounding DINO and `ee5bba1d82bb8749febdf90f45e84b687142ba03` for SAM 2. [Recorded model versions](masks/gdino_sam2_glass_dilate3/versions.json).

Each prompt was evaluated on the same preserved manifest of 152 frames from 13 TransCG test scenes, comprising 76 D435 and 76 L515 images. Masks are single-channel, 1280 by 720 PNGs named `<scene>_<idx>_<cam>.png`. All baseline runs use zero dilation. The corresponding reference mask is `depth<cam>-gt-mask.png`, with nonzero pixels defining the reference region.

For each frame, true positives are pixels present in both predicted and reference masks. False positives are predicted pixels outside the reference, and false negatives are reference pixels omitted from the prediction. Precision is TP divided by TP plus FP, recall is TP divided by TP plus FN, and IoU is TP divided by TP plus FP plus FN. Each reported score is the arithmetic mean of the per-frame scores, giving every frame equal weight. Empty predictions receive zero precision and recall when the reference contains glass. The implemented IoU convention is one when both masks are empty. [Scoring implementation](code/maskio.py), [Inference and averaging implementation](code/11_predict_masks.py).

All four per-frame CSVs, including the dilated condition, contain exactly the 152 manifest keys, with no duplicates. Recalculation from the CSVs reproduces the reported means. All 608 saved masks pass the binary-value, single-channel, full-resolution, and stored pixel-count checks. The manifest SHA-256 is `8687675134654ca5c203c0d8efea350b0d9e343acce75e0567fde66fbb162bcd`. [Validation receipt](results/predicted_masks/final_mask_validation.json).

## Prompt comparison

All scores in this table are percentages. Higher scores indicate closer agreement with the reference masks.

| Prompt | Camera | IoU | Precision | Recall |
| --- | --- | --- | --- | --- |
| glass | D435 | 46.60 | 88.51 | 48.40 |
| glass | L515 | 36.99 | 83.90 | 37.77 |
| glass | Overall | 41.79 | 86.21 | 43.08 |
| transparent bottle | D435 | 39.91 | 87.40 | 41.28 |
| transparent bottle | L515 | 32.07 | 88.58 | 32.81 |
| transparent bottle | Overall | 35.99 | 87.99 | 37.05 |
| plastic cup | D435 | 36.89 | 90.25 | 38.06 |
| plastic cup | L515 | 31.53 | 92.51 | 31.97 |
| plastic cup | Overall | 34.21 | 91.38 | 35.01 |

![Prompt comparison for IoU precision and recall across cameras](results/predicted_masks/prompt_comparison.png)

Glass has higher mean IoU and recall on both cameras than the two narrower prompts. Plastic cup has the highest overall mean precision. All three conditions have mean recall below 50 percent. These are exploratory comparisons on the project's test subset. Glass is the working baseline for the next experiment, with all three prompt results retained for reporting. [Comparison CSV](results/predicted_masks/prompt_comparison.csv).

The glass condition has a mean recall of 43.08 percent, corresponding to an average missed reference fraction of 56.92 percent per frame. Its 138 nonempty masks have mean precision 94.95 percent and recall 47.46 percent, showing that limited coverage also occurs in frames with a prediction. Mean glass IoU varies substantially by scene, from 11.50 percent in scene 91 to 78.19 percent in scene 48. [Per-scene results](results/predicted_masks/per_scene_comparison.csv).

## Failure analysis

| Prompt | Empty masks | Nonempty masks with zero overlap | Frames with IoU below 0.25 |
| --- | --- | --- | --- |
| glass | 14 of 152 | 0 | 42 |
| transparent bottle | 3 of 152 | 7 | 63 |
| plastic cup | 2 of 152 | 2 | 61 |

The glass condition has four empty D435 masks and ten empty L515 masks. The saved six lowest-IoU glass examples are all empty predictions. Their overlays show substantial reference object regions in green. Entire reference regions are missed. The saved final masks and score files do not include intermediate detection boxes, so attributing each failure to Grounding DINO or SAM 2 requires additional intermediate outputs. [Failure counts](results/predicted_masks/failure_counts.csv).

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

The two initial test overlays show object-level omissions alongside local boundary disagreement. The reference masks also include the dotted attached markers visible in these examples. Those reference pixels contribute to the reported coverage measurements. [D435 example](results/predicted_masks/gdino_sam2_glass/first_2/failure_41_216_1.jpg), [L515 example](results/predicted_masks/gdino_sam2_glass/first_2/failure_41_216_2.jpg).

## Fixed dilation and depth evaluation

The final mask condition uses the glass prompt with a fixed dilation radius of three pixels, implemented with a 7 by 7 elliptical kernel. This radius was chosen as an implementation of the requested small shared dilation. The same resulting masks are supplied to every mask-aware depth method.

| Condition | Camera | IoU | Precision | Recall |
| --- | --- | --- | --- | --- |
| Undilated glass | D435 | 46.60 | 88.51 | 48.40 |
| Dilated glass | D435 | 48.21 | 85.82 | 51.16 |
| Undilated glass | L515 | 36.99 | 83.90 | 37.77 |
| Dilated glass | L515 | 38.66 | 81.52 | 40.13 |
| Undilated glass | Overall | 41.79 | 86.21 | 43.08 |
| Dilated glass | Overall | 43.43 | 83.67 | 45.64 |

All table scores are percentages. Overall IoU increased by 1.64 percentage points and recall by 2.56 points, while precision decreased by 2.54 points. These are observed changes on the current subset. Confidence intervals for these changes have yet to be computed. [Dilation comparison CSV](results/predicted_masks/dilation_comparison.csv).

Although the command regenerated the predictions before dilation, direct pixel-by-pixel comparison confirmed that all 152 final masks exactly equal the original glass masks dilated with the specified kernel. The fourteen empty masks persisted, with four on D435 and ten on L515. Dilation expands existing predicted regions and preserves empty masks. Reference masks continue to define the evaluation target. [Validation receipt](results/predicted_masks/final_mask_validation.json).

The downstream depth experiments remain pending. They will evaluate how these prediction errors affect D, E, and G, with F included through the existing oracle-baseline comparison workflow. The final mask folder is ready for those experiments.

After the depth environment is ready, the existing runner can be called from `code/` with the final masks.

```bash
python 05_run_all_da3.py --device cuda --mask-dir ../masks/gdino_sam2_glass_dilate3 --skip-f --out all_gdino_sam2_glass_dilate3
```

## Result files

The raw summaries, per-frame CSVs, configurations, selected overlays, comparison tables, figure, and validation receipt are committed under `results/predicted_masks/`. Run logs are saved locally under the same directory and follow the repository's existing `*.log` ignore rule. The mask PNGs are saved on the lab machine and committed under `masks/gdino_sam2_glass/`, `masks/gdino_sam2_transparent_bottle/`, `masks/gdino_sam2_plastic_cup/`, and the final `masks/gdino_sam2_glass_dilate3/`. Each mask directory contains configuration and model-version metadata. The final folder contains all 152 masks, including the fourteen valid all-black predictions.

Logged generation times typically round to 0.2 seconds per frame. These timings exclude initial model loading and describe this observed run on the RTX 4080.
