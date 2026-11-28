# Person A results and Person B continuation

Person A completed the predicted-mask pipeline, the 152-frame pilot mask evaluation and the frozen 1,036-frame expansion across all 52 test scenes. The working input for the pilot depth methods remains `masks/gdino_sam2_glass_dilate3/`. The expansion is on the separate `masks-52-scenes` branch. Person B has provided the 152-frame predicted-mask depth runs at radii 0 and 3. The next depth task is controlled AnchorD initialization checks and repeated-seed comparisons. Depth on the 39 new scenes remains on hold.

## Mask preservation and control cases

Start with [PILOT_MASK_CONTROLS.md](PILOT_MASK_CONTROLS.md) for the latest received-results review and the CPU-only preservation check. The [empty case list](controls/pilot_masks/empty_cases.csv) contains all 14 empty pilot predictions, four D435 and ten L515, with hashes, paths and legacy F/G observations. [Four smoke frames](controls/pilot_masks/smoke_frames.json) cover an empty and nonempty case from each camera. All 1,948 existing mask PNGs and the frozen configuration/manifests have preservation fingerprints. Run `python code/18_verify_mask_handoff.py` before the controlled depth work.

The received A–E results support a camera-dependent global-method benefit: primary-mask L515 D improves from C's 20.66 cm MAE to 15.34 cm, while D435 D worsens from C's 1.04 cm to 1.67 cm. All comparisons involving F or G are provisional because their random initialization was not controlled as a paired experiment. Preserve the original runs and annotate the limitation, including for earlier oracle comparisons.

## Completed expansion

Read [EXPANDED_MASK_RESULTS.md](EXPANDED_MASK_RESULTS.md) and the [illustrated expansion report](reports/Person_A_Expanded_Findings.pdf). On the 39 scenes excluded from pilot prompt selection, 780 frames have mean IoU 34.58% [28.88, 40.62], precision 72.82% and recall 36.16%. There are 160 empty predictions. Among the 620 nonempty predictions, precision is 91.61% but recall remains 45.49%. The all-52 mean IoU is 36.65% across 1,036 frames. All 152 repeated pilot predictions match their originals pixel for pixel.

The expanded masks are in `masks/expanded_52_glass_dilate3/`, with their own frame list at `manifests/transcg_52.json`. Do not replace the original `manifest.json`. `results/expanded_52/` contains both cohort reports, all metric intervals, failure counts, per-scene results, exploratory paired camera contrasts and validation details. `python code/17_analyze_expansion.py` regenerates the extra diagnostic tables. The `glass` prompt, radius 3, thresholds 0.30/0.25, checkpoints and reference masks remain fixed. A later pilot diagnostic is described below; the expanded-set empties have not all been traced. The original pilot depth continuation below describes commands for use only after the team's comparison review; check Person B's actual branch/results before rerunning work.

## Completed pilot empty-mask diagnosis

The fixed-setting 16-frame rerun traced all 14 pilot empties plus two nonempty controls. All 16 final masks reproduced the saved masks exactly. Every empty case had zero retained DINO boxes: strongest query scores ranged from 0.191323 to 0.298015, below the frozen 0.30 box threshold, so SAM was never called. This explains the rerun path for pilot empties; it does not establish the cause of all 188 expanded-set empties or prove a benefit from changing thresholds.

The updated [illustrated PDF](reports/Person_A_Expanded_Findings.pdf) and [editable Word report](reports/Person_A_Expanded_Findings.docx) include the scores, diagnostic overlays and received depth-review status. Read [MASK_DIAGNOSTICS.md](MASK_DIAGNOSTICS.md) for the original traces and audit. No further GPU work is needed for this pilot diagnostic. Mask settings stay fixed while Person B completes the controlled depth comparisons.

Person B supplied the previously unpublished predicted-mask depth results in `predicted_results.zip`; their raw files are preserved separately from the committed experiment outputs. Both conditions cover all 152 frames, match the saved mask metrics and use the earlier F baseline with `skip_f=true`. The new control handoff describes the initialization limitation and the proposed corrective checks. No new depth inference was launched while preparing it.

## Pilot scope and remaining evaluation

The 152-frame count comes from the existing README and manifest. It covers 78 viewpoints across 13 scenes, with 76 images per camera. Statistical sufficiency for broad performance claims has yet to be established. The approximate 95 percent scene-bootstrap interval for the working masks' mean IoU is 33.72 to 53.27 percent. The analysis resamples whole scenes because their frames share content. [Pilot intervals](results/predicted_masks/pilot_scene_intervals.csv).

The proposal permits initial subsets and also includes a ClearGrasp real-test evaluation. The separate mask expansion is complete at 1,036 frames across all 52 official test scenes, with ten viewpoint indices per scene and four unavailable camera images. The original manifest remains the pilot baseline. The mask runner supports the separate frozen frame list, while the current depth runner still reads `manifest.json`. Any broader depth evaluation requires an agreed protocol and explicit frame selection without overwriting the baseline.

## Read these files first

| File or folder | Purpose |
| --- | --- |
| [MASK_RESULTS.md](MASK_RESULTS.md) | Pipeline, model versions, all prompt scores, camera breakdowns, dilation results, and failure analysis |
| [Illustrated findings PDF](reports/Person_A_Findings.pdf) and [editable Word document](reports/Person_A_Findings.docx) | Six-page visual explanation with charts, real overlays, scoring definitions, and conclusions |
| [REPORT.md](REPORT.md) | Earlier oracle-mask depth experiments and their interpretation |
| [code/11_predict_masks.py](code/11_predict_masks.py) | Person A's inference, scoring, resume, and failure-overlay script |
| [Final mask configuration](masks/gdino_sam2_glass_dilate3/config.json) | Prompt, thresholds, model IDs, and dilation radius |
| [Recorded model versions](masks/gdino_sam2_glass_dilate3/versions.json) | PyTorch/Transformers versions and actual checkpoint revisions |
| [Final per-frame scores](results/predicted_masks/gdino_sam2_glass_dilate3/per_frame.csv) | Mask quality for every manifest frame |
| [Validation receipt](results/predicted_masks/final_mask_validation.json) | Coverage, format, pixel-count, model-version, and exact-dilation checks |
| [DATASET_ACQUISITION.md](DATASET_ACQUISITION.md) | Selective acquisition and recovery instructions for a fresh machine |

## What Person A implemented

Grounding DINO Tiny detects boxes from an RGB image and text prompt. SAM 2.1 Small receives those boxes and generates masks. The union of the masks becomes the frame's glass prediction. The detector uses box threshold 0.30 and text threshold 0.25. The pretrained models run in inference mode. Every prompt was evaluated at zero dilation and the same three-pixel dilation radius, giving six pilot conditions.

| Condition | Mean IoU | Mean precision | Mean recall |
| --- | --- | --- | --- |
| glass | 41.79% | 86.21% | 43.08% |
| transparent bottle | 35.99% | 87.99% | 37.05% |
| plastic cup | 34.21% | 91.38% | 35.01% |
| glass with three-pixel dilation | 43.43% | 83.67% | 45.64% |
| transparent bottle with three-pixel dilation | 37.69% | 85.67% | 39.40% |
| plastic cup with three-pixel dilation | 35.88% | 88.99% | 37.20% |

Each score is calculated per image and averaged with equal frame weight. The subset contains 76 D435 and 76 L515 frames from 13 test scenes. Prompt selection is an exploratory comparison on this subset. The glass prompt and a fixed three-pixel dilation were selected during Person A's work. Confirm this shared radius with Person A when coordinating the depth runs.

The dilated masks use a 7 by 7 elliptical kernel. All 456 were verified pixel by pixel to equal dilation of their corresponding saved original predictions. The repository contains 912 masks across six conditions. Final mean IoU is 48.21 percent on D435 and 38.66 percent on L515. Fourteen masks are empty, comprising four D435 and ten L515 frames.

Failure inspection found entire missed bottles and containers, partial coverage of multi-object scenes, and some non-reference object detections with narrower prompts. The low recall and empty masks are measured outcomes. Their effect on depth remains to be evaluated.

## Mask interface and available data

The final directory is already committed to the branch. Each PNG follows this interface.

```text
masks/gdino_sam2_glass_dilate3/<scene>_<idx>_<cam>.png
```

Each image is single-channel uint8, 1280 by 720, with zero for background and 255 for predicted glass. All-black predictions are valid files. Preserve those files in the evaluation. Camera 1 is D435 and camera 2 is L515. All three undilated and all three dilated prompt folders are committed for comparison.

Use the existing `manifest.json` throughout the depth comparison. Its SHA-256 is `8687675134654ca5c203c0d8efea350b0d9e343acce75e0567fde66fbb162bcd`. The raw TransCG subset and metadata were acquired and verified on `dh2020pc03` under Person A's project directory. They occupy approximately 0.332 GB across 608 PNGs and one metadata file. A new machine can obtain that subset using the selective downloader. [Dataset instructions](DATASET_ACQUISITION.md).

The depth runner already uses `--mask-dir` for method inputs and the dataset ground-truth mask for scoring. A predicted mask's quality or area therefore affects the method while the reference scoring region stays defined by the dataset. [Depth runner](code/05_run_all_da3.py).

## Tested environment and reproduction

Segmentation ran on `dh2020pc03`, an RTX 4080 machine with 16 GB GPU memory, using Python 3.12.16, PyTorch 2.8.0+cu126, torchvision 0.23.0+cu126, and Transformers 4.57.1. The venv in Person A's lab checkout is `venv/`. CUDA calculations, model loading, synthetic SAM 2 inference, and the full real-image runs succeeded. The SAM 2 video-versus-image configuration warning appeared during the successful runs.

The raw dataset, local venv, downloaded model weights, and depth caches are machine-local assets. Coordinate account access and GPU usage with the teammate. Run lab commands in the lab SSH terminal and resolve dataset paths on that machine.

To reproduce segmentation from the project root after activating a compatible environment, use the existing script.

```bash
python code/11_predict_masks.py --prompt glass
python code/11_predict_masks.py --prompt "transparent bottle"
python code/11_predict_masks.py --prompt "plastic cup"
python code/11_predict_masks.py --prompt glass --dilate 3
python code/11_predict_masks.py --prompt "transparent bottle" --dilate 3
python code/11_predict_masks.py --prompt "plastic cup" --dilate 3
```

Completed matching masks are reused. A configuration mismatch raises an error. Existing final predictions can be scored with `python code/11_predict_masks.py --prompt glass --dilate 3 --score-only`.

## Person B continuation

The commands below record the original single-run workflow and do not implement the new paired random-state controls. Do not use their F/G differences as controlled evidence. Use [PILOT_MASK_CONTROLS.md](PILOT_MASK_CONTROLS.md) to prepare the updated harness first.

Bring the published `masks` branch's deliverables into the experiments checkout through the team's branch-review workflow. The key inputs are the final mask folder, the preserved manifest, and the existing oracle results at `results/lab/all_oracle.csv`.

The lab's JAX 0.7.1, AnchorD, and DA3 depth environment still needs inspection. `setup_lab.sh` describes the original depth dependencies and creates a venv as its first step. Account for any existing venv when continuing setup. Segmentation setup establishes PyTorch GPU access. Verify JAX GPU access when preparing the depth run.

From `code/`, first run a two-frame depth smoke test with a dedicated output name.

```bash
python 05_run_all_da3.py --device cuda --mask-dir ../masks/gdino_sam2_glass_dilate3 --skip-f --limit 2 --out smoke_predicted_glass_dilate3
```

After checking its outputs and timing, run the full 152-frame condition.

```bash
python 05_run_all_da3.py --device cuda --mask-dir ../masks/gdino_sam2_glass_dilate3 --skip-f --out all_gdino_sam2_glass_dilate3
```

These commands use full resolution by default. The runner is resumable with matching settings. `--skip-f` omits F from the new run's CSV because F uses no mask. The existing mask-study comparison script supplies F from the oracle run and compares matching frames.

```bash
python 04_breakdowns.py ../results/all_gdino_sam2_glass_dilate3.csv
python 10_mask_study.py gdino_sam2_glass_dilate3
```

The first command generates the predicted run's breakdowns. The second compares the oracle and predicted-mask conditions, including G versus the oracle F rows. It also reports the shared frame count and any dropped frames. Include those counts when reporting results. The existing erosion/dilation conditions can be included by adding their condition names to the second command.

Person B's remaining deliverables are publishing the received runs with their provenance and initialization caveat, implementing controlled AnchorD repeats, and updating per-camera comparisons, paired differences, scene-bootstrap uncertainty, charts and the experiment/report section. Integrate Person A's mask-method section from `MASK_RESULTS.md` into the combined report. The A–E predicted-mask runs already exist; the controlled AnchorD conclusions remain pending.

## Person B review checklist

Read this handoff, `MASK_RESULTS.md` and `REPORT.md`. Use `masks/gdino_sam2_glass_dilate3/` with the original manifest and reference scoring regions for the pilot comparison. Check the depth environment and any existing predicted-mask depth results before scheduling a new run. When the agreed review is complete, use the documented smoke test and compare the predicted-mask condition with the saved oracle results and F baseline. Coordinate GPU usage with the team and report per-camera results, matching-frame coverage, confidence intervals and failures.
