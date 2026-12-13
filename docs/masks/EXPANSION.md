# Frozen 52-scene mask expansion

Run commands from the repository root. Results are already recorded; these instructions describe reproduction.

## Results

The frozen glass-prompt pipeline completed evaluation on 1,036 camera frames from all 52 TransCG test scenes. On the 39 scenes excluded from pilot prompt selection, mean IoU is 34.58% [28.88, 40.62], precision is 72.82%, and recall is 36.16%. One in five new-scene predictions is empty. Coverage remains limited even among nonempty predictions.

The 39-scene result is the primary estimate for scenes excluded from prompt selection. The all-52 summary also includes the 13 pilot scenes. The original 152-frame development result is retained separately.

### Cohort results

Means are arithmetic averages of per-frame scores. Brackets show approximate 95% whole-scene bootstrap intervals, 10,000 replicates and seed 0. Empty predictions receive zero precision and recall. All reference masks in this run have nonzero foreground.

| Cohort | Camera | Frames | Scenes | IoU and 95% CI | Precision | Recall | Empty |
|---|---|---:|---:|---|---:|---:|---:|
| new_39 | D435 | 390 | 39 | 39.80% [32.87, 46.90] | 77.28% | 41.82% | 57 |
| new_39 | L515 | 390 | 39 | 29.35% [24.10, 35.06] | 68.36% | 30.50% | 103 |
| new_39 | overall | 780 | 39 | 34.58% [28.88, 40.62] | 72.82% | 36.16% | 160 |
| all_52 | D435 | 518 | 52 | 41.89% [36.01, 48.02] | 79.19% | 44.09% | 65 |
| all_52 | L515 | 518 | 52 | 31.41% [26.70, 36.44] | 70.94% | 32.65% | 123 |
| all_52 | overall | 1036 | 52 | 36.65% [31.63, 41.89] | 75.06% | 38.37% | 188 |

![Pilot and expanded mean scores with scene intervals](../../reports/figures/expanded_52/cohort_scores.png)

The pilot mean IoU was 43.43%. Its scenes were used in prompt selection, so the displayed cohort differences are descriptive. The all-52 result is not an independent validation set. Ten viewpoints per scene is a practical coverage design, rather than a power calculation for downstream depth differences.

### Empty masks and incomplete coverage

On the 39 new scenes, 160 of 780 masks are empty (20.51%). The counts are 57/390 for D435 (14.62%) and 103/390 for L515 (26.41%). Of the 620 nonempty masks, one has zero overlap with its reference. Overall, 300/780 new-scene frames have IoU below 0.25.

Among the 620 nonempty new-scene predictions, mean IoU is 43.50%, precision is 91.61%, and recall is 45.49%. These conditional scores describe a selected subset and do not replace the complete-cohort results. They show that omissions persist when a mask is produced.

![Empty prediction rates and scores conditional on nonempty predictions](../../reports/figures/expanded_52/failure_diagnostics.png)

The original saved final masks did not retain the intermediate detector boxes or individual SAM masks. A later fixed-setting rerun traced all 14 known pilot empties and two nonempty controls, as described below. The 188 expanded-set empties have not all been traced; the cohort scores alone do not identify their internal causes.

### Pilot empty-mask diagnosis

The 16-frame diagnostic reproduced every saved final mask exactly. All 14 pilot empties (four D435, ten L515) had zero retained DINO boxes, so SAM was never called. Their strongest raw query scores ranged from **0.191323 to 0.298015**, all below the fixed **0.30 box threshold**. The pinned processor accepts a candidate only when its maximum sigmoid token score is greater than the box threshold, before extracting text labels. This model score is not accuracy, IoU or a calibrated probability.

![Strongest query scores for all 16 diagnostic frames](../../reports/figures/expanded_52/pilot_detector_scores.png)

The two nonempty controls retained three and one boxes and produced 63,673 and 34,104 final foreground pixels. Their recalls remained 49.59% and 42.95%, so producing a mask does not establish complete coverage. There was no observed retained-box/entirely-empty-SAM outcome in these selected pilot cases.

![Pilot diagnostic overlays with two empties and two nonempty controls](../../reports/figures/expanded_52/pilot_diagnostic_examples.png)

These observations concern the current rerun; historical intermediate outputs are unavailable. They explain the pilot no-box path, not why the model assigned low scores, whether lowering a threshold would improve accuracy, or the path for every expanded-set empty. Clutter and oblique views are visible but have not been isolated as causal factors. The prompt, thresholds, dilation and reference masks remain fixed.

The [diagnostic findings and evidence](../../results/mask_diagnostics/pilot_20261128T212040Z_402198/FINDINGS.md) include all 120 original trace files, SHA-256 inventory, detector scores and an independent CPU audit. That audit checked case/run/CSV consistency, per-box unions, dilation and final-mask equality. All 1,948 preserved mask PNGs and frozen configurations passed the lab preservation checks before and after inference. See [MASK_DIAGNOSTICS.md](DIAGNOSTICS.md) for reproduction details.

### Camera comparison

An exploratory paired comparison matches D435 and L515 at each available scene/viewpoint. Across 390 paired viewpoints in the 39 new scenes, mean D435 minus L515 IoU is 10.46 percentage points, with an approximate scene-bootstrap interval of [5.94, 15.16]. Across all 52 scenes there are 516 complete pairs and four single-camera viewpoints. Camera, viewpoint and capture appearance vary together, so this comparison does not isolate a hardware cause. See [paired camera differences](../../results/expanded_52/paired_camera_differences.csv).

### Visual review

Green denotes reference-only regions, yellow overlap, and red prediction-only regions. Review covered the two initial scene-5 examples and all six saved lowest-IoU overlays. The six lowest-IoU overlays are tied at zero and all happen to be L515 images. They are selected failure illustrations and cannot establish the camera failure rates by themselves.

![Scene 5 viewpoint 0 D435](../../results/predicted_masks/expanded_52_glass_dilate3/first_2/failure_5_0_1.jpg)

Scene 5, viewpoint 0, D435. IoU 42.56%, precision 97.79%, recall 42.98%. The left bowl-like region has substantial overlap, while the central cylindrical reference region and attached strips remain largely green.

![Scene 5 viewpoint 0 L515](../../results/predicted_masks/expanded_52_glass_dilate3/first_2/failure_5_0_2.jpg)

The paired L515 view has IoU 9.87%, precision 79.26%, recall 10.13%. Coverage of the bowl-like reference region is much smaller, while the central cylindrical region remains green. These are two views of one scene, not a causal camera experiment.

![Scene 8 viewpoint 32 L515](../../results/predicted_masks/expanded_52_glass_dilate3/failure_8_32_2.jpg)

Scene 8, viewpoint 32, L515. Three bottle-shaped reference regions and their dotted attachments remain green. The saved prediction is empty, with zero IoU and recall. This is an entire-output omission, rather than boundary disagreement alone.

![Scene 11 viewpoint 0 L515](../../results/predicted_masks/expanded_52_glass_dilate3/failure_11_0_2.jpg)

Scene 11, viewpoint 0, L515. Utensil-shaped and circular mesh-like reference regions remain green with an empty prediction. Their appearance warrants checking how the glass prompt relates to the range of reference object categories. This image does not establish their material composition or the cause of the missed output.

### Preservation and validation

All 1,036 saved masks were decoded and checked for exact manifest coverage, single-channel uint8 format, dimensions 1280 by 720, binary values 0/255 and agreement with recorded predicted-pixel counts. Stored recall and reference areas imply integer true-positive counts that reproduce precision and IoU. Every published group mean and bootstrap interval was independently recalculated from the per-frame CSV.

All 152 repeated pilot predictions match the original glass-plus-dilation masks pixel for pixel. The 1,023 protected original pilot artifacts still match their frozen fingerprints. Model IDs, checkpoint revisions and settings agree with the protocol. The original pilot manifest, masks and results are unchanged.

The acquisition receipt lists all 4,145 selected original files. The raw RGB/reference PNGs remain on the lab machine and were absent from the copied review bundle. Local review therefore verifies mask pixels and recorded score arithmetic, while direct pixelwise overlap against raw reference files remains covered by the lab evaluation rather than an independent local recomputation. [Validation receipt](../../results/expanded_52/validation.json).

### Frozen configuration and mask interface

Prompt glass; dilation radius 3 pixels using a 7 by 7 elliptical kernel; box threshold 0.30; text threshold 0.25. The detector is IDEA-Research/grounding-dino-tiny and the segmenter is facebook/sam2.1-hiera-small. Both use the original pilot checkpoint revisions, recorded in the [protocol](../../manifests/transcg_52_protocol.json) and [model versions](../../masks/expanded_52_glass_dilate3/versions.json).

Released reference masks retain the dotted tracking attachments. Their optical transparency and contribution to the score deficit remain unresolved. No reference region was removed or relabeled. See [marker audit](MARKERS.md).

The expansion mask evaluation and pilot empty-mask diagnosis are complete.
Current depth comparisons use the [corrected L515 analysis](../../results/transcg_metric_l515_v1/README.md): global D reduces mean glass MAE from 5.155 to 3.817 cm, a paired difference of -1.338 cm [-1.903, -0.827]. On D435, D is worse than C, 1.674 versus 1.044 cm. The earlier L515 values used incorrect physical units and are superseded.

The controlled AnchorD radius-3 G minus F difference is +1.438 cm [0.766, 2.247] on D435 and -0.197 cm [-0.426, +0.016] on corrected L515. The L515 comparison is inconclusive. See [current findings](../FINDINGS.md) for interpretation and limits. The 39 new scenes have segmentation evaluation only; no additional-scene depth result is claimed. Retain the fixed masks.

Useful artifacts include [all per-frame scores](../../results/predicted_masks/expanded_52_glass_dilate3/per_frame.csv), [all metric intervals](../../results/expanded_52/mask_quality.csv), [failure counts](../../results/expanded_52/failure_counts.csv), [per-scene scores](../../results/expanded_52/per_scene.csv), and the [lab procedure](EXPANSION.md). The original pilot report remains available separately.

Scene photographs and released reference masks are from [TransCG](https://graspnet.net/transcg), by Hongjie Fang, Hao-Shu Fang, Sheng Xu and Cewu Lu. Overlays and charts were produced by the project evaluation scripts.

## Frozen selection and reproduction

Completed on 2026-11-28 on branch `masks-52-scenes`. All 1,036 masks and both cohort reports were generated on `dh2020pc03` and reviewed locally. New-scene mean IoU is 34.58% [28.88, 40.62]; all-52 mean IoU is 36.65% [31.63, 41.89]. All 152 repeated pilot predictions match the originals pixel for pixel. See [EXPANDED_MASK_RESULTS.md](EXPANSION.md) for findings, examples and validation. The procedure below records the frozen experiment. New depth runs remain on hold.

### Scope and preservation

The separate frame list contains **1,036 camera frames**, 518 D435 and 518 L515, across all 52 TransCG test scenes. It selects ten viewpoint indices per scene, giving 520 viewpoints. Four existing pilot viewpoints have only one available camera frame. The selection includes every original pilot frame.

The **39 scenes excluded from the pilot contribute 780 frames**. The original 13 scenes contribute 256, including their 152 pilot frames. Report the new 39 scenes separately and all 52 together. The all-52 result includes the scenes used to select the prompt and dilation.

Ten viewpoints per scene is a practical coverage design. It does not establish statistical power for downstream depth comparisons. Nearby images remain correlated. Reports use whole-scene bootstrap intervals rather than treating frames as independent observations.

The pilot `manifest.json`, masks and results remain unchanged. The protocol records hashes of 1,023 existing pilot artifacts and verifies them before acquisition, inference and reporting, and after successful completion. On this branch, commands also refuse altered settings or an edited expanded frame list.

| Purpose | Expansion location |
|---|---|
| Frame list | `manifests/transcg_52.json` |
| Frozen settings, selection and pilot hashes | `manifests/transcg_52_protocol.json` |
| Original dataset files | `data_expansion_52/transcg/` |
| Predicted masks | `masks/expanded_52_glass_dilate3/` |
| Per-frame scores and failure images | `results/predicted_masks/expanded_52_glass_dilate3/` |
| Acquisition receipt and two-cohort report | `results/expanded_52/` |

### Frozen settings

| Setting | Value |
|---|---|
| Text prompt | `glass` |
| Dilation | Radius 3 pixels, OpenCV elliptical 7 × 7 kernel |
| Box threshold | 0.30 |
| Text threshold | 0.25 |
| Detector | `IDEA-Research/grounding-dino-tiny` |
| Detector revision | `a2bb814dd30d776dcf7e30523b00659f4f141c71` |
| Segmenter | `facebook/sam2.1-hiera-small` |
| Segmenter revision | `ee5bba1d82bb8749febdf90f45e84b687142ba03` |
| Transformers | 4.57.1 |

Do not change these settings based on expansion scores. Any future tuning needs its own development data and experiment identity.

### Frame selection and acquisition

The released metadata defines the 52 test scenes. Selection uses source ZIP indexes to require RGB, sensor depth, reference depth and reference mask for each camera frame. It retains the pilot viewpoints and fills to ten using the largest remaining distance in viewpoint-index space, with deterministic seeded tie breaking. New viewpoints must have both cameras. Viewpoint-index distance is a coverage heuristic, rather than a measured geometric camera separation. No mask scores or model outputs were used to select frames.

The original source is the [TransCG project](https://graspnet.net/transcg). Acquisition uses the [dataset mirror](https://huggingface.co/datasets/fusinjay/transcg) pinned to revision `f667995c1d6dfc5438006f24bf05eae0e7d74ea9`. The protocol freezes selected ZIP-entry sizes and CRCs. These checks provide reproducibility and corruption detection, but do not independently authenticate every mirror file against the official host.

The selection contains **4,145 original files**, totaling **2,325,409,630 bytes extracted** and 2,131,090,383 compressed bytes. Network transfer also includes ZIP indexes and range-read overhead. The downloader saves selected files without retaining full ZIP archives. It checks sizes, CRCs and PNG headers, resumes matching files, and preserves existing mismatches for inspection. Reference masks are never modified. Keep the separate raw-data directory out of Git.

### Coordinated lab steps

Run these commands **on `dh2020pc03`** in the lab SSH terminal. They create a separate checkout and reuse the installed Python 3.12 venv and cached models. Verify each stage's output before continuing. If `$HOME/CSC478-Expansion` already exists, stop before cloning over it and inspect that checkout first.

```bash
cd "$HOME"
git clone --branch masks-52-scenes --single-branch \
  https://github.com/Mehtab-Cheema26/CSC478-Transparent-Depth.git CSC478-Expansion
cd "$HOME/CSC478-Expansion"
source "$HOME/CSC478-Transparent-Depth/venv/bin/activate"
python code/13_prepare_expansion.py --plan
du -sh "$HOME"
```

The filesystem free-space check does not measure your personal 30 GB quota. Allow roughly another 2.33 GB for original files plus masks, results and temporary files. If home usage is close to the quota, resolve space before downloading.

Inside the existing tmux session, use a new window for this checkout (`Ctrl-b`, then `c`) and reactivate the existing venv if needed. Once space is checked, download and verify the isolated subset.

```bash
cd "$HOME/CSC478-Expansion"
source "$HOME/CSC478-Transparent-Depth/venv/bin/activate"
python -u code/13_prepare_expansion.py --download
python code/13_prepare_expansion.py --verify
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print((torch.ones(2, device='cuda') + 1).tolist())"
bash code/run_expansion_masks.sh --check-data
bash code/run_expansion_masks.sh --limit 2
```

Share the two-frame output and inspect its masks before starting the complete batch. A low score alone is not permission to tune the frozen settings. The two-frame report lives in `first_2/` and does not replace the complete report.

```bash
bash code/run_expansion_masks.sh
python code/14_summarize_expansion.py
```

The full mask command resumes existing expansion masks with matching configuration. An interrupted download can be restarted with `--download`. A leftover `.download` file from a hard termination requires inspection before removing that one incomplete file. Never clear pilot folders to resume.

### Overnight alternative

For the user's requested unattended overnight run, the following launcher performs the CUDA check, download, verification, two-frame inference, full mask batch and both cohort reports in sequence. A command failure stops the job and records the failing stage. Once the two-frame command succeeds, it proceeds automatically with the agreed settings. Visual review happens in the morning and does not tune this experiment. No depth command is included.

After cloning this branch and checking available home space, launch from any lab terminal. This starts a separate detached tmux session, including when your terminal is already inside tmux.

```bash
tmux new-session -d -s masks52 'cd "$HOME/CSC478-Expansion" && bash code/run_expansion_overnight.sh'
cat "$HOME/CSC478-Expansion/results/expanded_52/overnight_status.txt"
```

The status file may take a moment to appear. It reports `RUNNING`, `COMPLETE` or `FAILED` and names the timestamped log. After confirming it is running, disconnecting SSH does not interrupt tmux. Do not start a second copy while this job is running.

In the morning, read the same status file and `results/expanded_52/MASK_QUALITY.md`. If it reports failure, share the status and the end of the named log. Resume only after identifying the cause. A machine reboot or forced termination can leave the last status at `RUNNING`; also check `tmux has-session -t masks52` when interpreting it.

### Reporting and next decision

The report produces six rows covering new-39 and all-52 cohorts, each for D435, L515 and overall. It requires complete frame coverage, reports mean per-frame IoU, precision and recall, empty predictions and approximate 95% scene-bootstrap intervals using 10,000 replicates with seed 0. It does not calculate metrics by pooling every foreground pixel across images.

Review representative successes and failures, both cameras and no-detection cases. Keep the marker attachment issue visible in the interpretation. See [MARKER_AUDIT.md](MARKERS.md).

**Current status, December 1:** the original 152-frame predicted-mask results and controlled repeated-seed AnchorD pilot have been reviewed. Depth on the 39 new scenes remains on hold pending a separate broader-evaluation protocol. The expansion scripts do not launch depth estimation. ClearGrasp evaluation and corrected qualitative illustrations are complete; see [current findings](../FINDINGS.md).

### Local verification

```powershell
py -3.13 -m unittest discover -s code -p test_expansion.py -v
py -3.13 -m unittest discover -s code -p test_acquire_transcg.py -v
```

Preparation reads remote ZIP indexes without downloading the selected image files. Offline tests cover selection, frozen run identity, pilot artifact preservation, acquisition resume and separate cohort reporting. Lab GPU inference completed successfully. The copied result bundle passed local checks for all 1,036 masks, score arithmetic, summaries, intervals and pilot reproduction. Raw reference images remain on the lab machine. `python code/17_analyze_expansion.py` regenerates the additional failure counts, per-scene means and exploratory paired camera contrasts from the saved scores without model inference.
