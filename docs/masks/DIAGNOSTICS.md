# Frozen mask pipeline diagnostics

The diagnostic code observes the original DINO/SAM prediction function. The prompt, thresholds, checkpoint revisions, segmentation call, box chunk size and three-pixel dilation remain fixed. No depth method or original mask is changed. The diagnostic output records which stage produced foreground during a rerun and whether the final prediction matches the saved mask.

## Selected frames

The default run uses the four existing pilot smoke cases: empty D435 `98_0_1`, empty L515 `94_90_2`, and nonempty paired examples `41_216_1` and `41_216_2`. These are selected diagnostic cases, not a representative sample or a new estimate of failure frequency.

`--all-empty` includes all 14 known pilot empties and the same two nonempty controls, giving 16 images. All selected frames belong to the original 13 pilot scenes. This task does not launch depth evaluation on the 39 new scenes.

## Lab observations, November 28, 2026

The completed 16-frame diagnostic used commit `24931e32cba2d9a9a8282d96b9b05eb46854cfb7` on `dh2020pc03`. The run directory is `/student/cheem133/CSC478-Mask-Diagnostics/diagnostics/mask_pipeline/pilot_20261128T212040Z_402198`. The earlier four-frame smoke run also completed. All 120 trace files were transferred and independently reviewed locally; the preserved traces, audit and contact sheets are in [the evidence folder](../../results/mask_diagnostics/pilot_20261128T212040Z_402198/FINDINGS.md).

| Cases | Frames | Rerun observation | Changed pixels versus saved masks |
|---|---:|---|---:|
| All known pilot empties (4 D435, 10 L515) | 14 | Zero retained DINO boxes; SAM was never called | 0 in every frame |
| Nonempty control `41_216_1` (D435) | 1 | 3 retained boxes; 63,673 final foreground pixels | 0 |
| Nonempty control `41_216_2` (L515) | 1 | 1 retained box; 34,104 final foreground pixels | 0 |

The pre-run and post-run preservation checks passed for all 1,948 saved masks and frozen manifests/configurations. All 16 diagnostic final masks reproduced their saved counterparts exactly.

In this rerun, every known pilot empty followed the detector no-retained-box path. Their maximum query scores ranged from **0.191323 to 0.298015**, all below the fixed **0.30** box threshold. The pinned processor retains only scores strictly greater than that threshold, before extracting text labels. Thus the box-score filter alone accounts for zero retained boxes in these cases; the 0.25 text threshold and SAM were not reached for any candidate box. See the [Transformers 4.57.1 postprocessor](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/grounding_dino/processing_grounding_dino.py).

There was no observed case of retained boxes followed by an entirely empty SAM union. This does not establish the path for the 188 expanded-set empties, locate the cause of partial coverage, or prove that SAM would succeed with other boxes. Historical intermediate outputs were not saved. Clutter and oblique views are visible in the images but were not isolated experimentally as causes of low scores. Prompt, thresholds and dilation remain frozen; no new depth runs were performed.

## What is recorded

Each frame has its own directory containing:

| File | Meaning |
|---|---|
| `detector.json` | Retained DINO boxes, scores and labels, plus the top raw query scores before postprocessing |
| `detector_boxes.jpg` | Retained boxes drawn on the RGB image |
| `sam_box_NNN.png` | Full-resolution, undilated foreground mask for one retained box |
| `sam_boxes.json` | Per-box foreground area, mask-logit range and SAM's predicted quality score when available |
| `sam_union.png` | Union of all returned per-box masks before dilation |
| `final_dilate3.png` | Final mask after the original radius-3 elliptical dilation |
| `prediction_overlay.jpg` | Green reference-only regions, yellow overlap and red prediction-only regions |
| `case.json` | Stage classification, scores, input hashes and pixelwise comparison with the preserved final mask |

The run directory also contains fixed settings and completion status in `run.json`, environment information in `versions.json`, a combined `summary.csv` and a readable `SUMMARY.md`. Runtime errors produce a failed run status and are never converted into empty predictions.

The observed stage classifications are:

- `no_retained_dino_boxes`: no boxes survived the original detector postprocessing; SAM was not called.
- `boxes_but_no_sam_foreground`: retained boxes were sent to SAM, but their processed masks contained no selected pixels.
- `nonempty_prediction`: the union contains foreground. Individual boxes may still have empty masks.

These labels describe the output path. Retained boxes may be poorly located, so an empty SAM result does not by itself prove that SAM is the underlying cause. Raw DINO query scores and SAM's predicted quality scores are not calibrated probabilities or measured ground-truth IoU.

DINO's masked and padded text logits deliberately contain negative infinity, which maps to a zero sigmoid score. The logger accepts and counts those positions while still rejecting NaN or positive infinity. It records query scores and counts as finite JSON values. See the pinned [Transformers 4.57.1 contrastive embedding implementation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/grounding_dino/modeling_grounding_dino.py). An initial lab diagnostic attempt stopped because the logger incorrectly rejected this normal padding; it produced no completed case classifications. The corrected logger was used for both completed runs above; retain the failed run directory as a separate record.

Historical intermediate outputs were not saved. A diagnostic rerun therefore describes the current fixed-setting execution. Always check `historical_mask_reproduced` and `changed_pixels`. A changed final mask limits what can be inferred about the earlier run; even matching final masks do not prove every historical intermediate was identical.

## Preservation and inputs

The new entry point is `code/19_diagnose_masks.py`. Its observation callback reuses `predict` in `11_predict_masks.py`; the original caller continues to run without a callback. Before and after inference, the existing CPU verifier checks all 1,948 saved mask PNGs and the frozen configuration/manifests. No files are written into the preserved mask or result folders.

The selected RGB and reference-mask files are checked against the frozen acquisition receipt using size and CRC. Receipt entry signatures must also match the original protocol. An alternate `--data-root` can point to the existing expanded data directory in another checkout, without copying or downloading images.

The original segmentation environment is required: the saved PyTorch version and Transformers 4.57.1. Checkpoints and processors use the original recorded revisions with `local_files_only=True`. Missing cached files cause an error rather than a download. The script checks for other active GPU compute processes before loading models and stops if one is present; coordinate GPU use with the teammate before launching.

## Coordinated lab run

Use a fresh checkout because the shared Git history was rewritten. The original lab checkout's venv and downloaded data can be reused by absolute path. Keep those existing folders intact.

```bash
cd "$HOME"
git clone --branch mask-diagnostics --single-branch \
  https://github.com/Mehtab-Cheema26/CSC478-Transparent-Depth.git CSC478-Mask-Diagnostics
cd "$HOME/CSC478-Mask-Diagnostics"
source "$HOME/CSC478-Transparent-Depth/venv/bin/activate"

python code/19_diagnose_masks.py \
  --data-root "$HOME/CSC478-Expansion/data_expansion_52/transcg" --check-data

python -u code/19_diagnose_masks.py \
  --data-root "$HOME/CSC478-Expansion/data_expansion_52/transcg"
```

If the diagnostic checkout already exists, inspect its status and branch before updating it. Do not clone over an existing directory or merge old history. If a teammate's GPU process is still active, coordinate its completion rather than terminating it.

The first command after activation is CPU-only and creates no diagnostic output. The inference command uses four frames and prints its new output directory. Each run gets a unique directory under `diagnostics/mask_pipeline/`. A supplied `--run-name` must be a safe, unused directory name. Existing runs are never overwritten. Generated diagnostic directories are ignored by Git until their evidence is reviewed.

Review the four-frame output before using `--all-empty` for the 16-frame diagnostic set during an agreed GPU reservation. Do not adjust the prompt or thresholds to make the selected examples succeed. Any future tuning requires its own development protocol and evaluation.

## Offline validation

```bash
python -m unittest discover -s code -p test_mask_diagnostics.py -v
```

The tests use fake detector/SAM outputs and need no Torch installation, pretrained weights or GPU. They distinguish no-box and empty-SAM paths, check nine-box chunk mapping, confirm that observing the prediction preserves its union, reject invalid traces and changed input checksums, protect existing run directories and test the shared-GPU process check. The recorded real-model traces and mask agreement were verified on the lab GPU. Any new diagnostic run must verify its own traces and agreement.
