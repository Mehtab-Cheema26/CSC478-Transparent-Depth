# Frozen 52-scene mask expansion

Completed on 2026-11-28 on branch `masks-52-scenes`. All 1,036 masks and both cohort reports were generated on `dh2020pc03` and reviewed locally. New-scene mean IoU is 34.58% [28.88, 40.62]; all-52 mean IoU is 36.65% [31.63, 41.89]. All 152 repeated pilot predictions match the originals pixel for pixel. See [EXPANDED_MASK_RESULTS.md](EXPANDED_MASK_RESULTS.md) for findings, examples and validation. The procedure below records the frozen experiment. New depth runs remain on hold.

## Scope and preservation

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

## Frozen settings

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

## Frame selection and acquisition

The released metadata defines the 52 test scenes. Selection uses source ZIP indexes to require RGB, sensor depth, reference depth and reference mask for each camera frame. It retains the pilot viewpoints and fills to ten using the largest remaining distance in viewpoint-index space, with deterministic seeded tie breaking. New viewpoints must have both cameras. Viewpoint-index distance is a coverage heuristic, rather than a measured geometric camera separation. No mask scores or model outputs were used to select frames.

The original source is the [TransCG project](https://graspnet.net/transcg). Acquisition uses the [dataset mirror](https://huggingface.co/datasets/fusinjay/transcg) pinned to revision `f667995c1d6dfc5438006f24bf05eae0e7d74ea9`. The protocol freezes selected ZIP-entry sizes and CRCs. These checks provide reproducibility and corruption detection, but do not independently authenticate every mirror file against the official host.

The selection contains **4,145 original files**, totaling **2,325,409,630 bytes extracted** and 2,131,090,383 compressed bytes. Network transfer also includes ZIP indexes and range-read overhead. The downloader saves selected files without retaining full ZIP archives. It checks sizes, CRCs and PNG headers, resumes matching files, and preserves existing mismatches for inspection. Reference masks are never modified. Keep the separate raw-data directory out of Git.

## Coordinated lab steps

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

## Overnight alternative

For the user's requested unattended overnight run, the following launcher performs the CUDA check, download, verification, two-frame inference, full mask batch and both cohort reports in sequence. A command failure stops the job and records the failing stage. Once the two-frame command succeeds, it proceeds automatically with the agreed settings. Visual review happens in the morning and does not tune this experiment. No depth command is included.

After cloning this branch and checking available home space, launch from any lab terminal. This starts a separate detached tmux session, including when your terminal is already inside tmux.

```bash
tmux new-session -d -s masks52 'cd "$HOME/CSC478-Expansion" && bash code/run_expansion_overnight.sh'
cat "$HOME/CSC478-Expansion/results/expanded_52/overnight_status.txt"
```

The status file may take a moment to appear. It reports `RUNNING`, `COMPLETE` or `FAILED` and names the timestamped log. After confirming it is running, disconnecting SSH does not interrupt tmux. Do not start a second copy while this job is running.

In the morning, read the same status file and `results/expanded_52/MASK_QUALITY.md`. If it reports failure, share the status and the end of the named log. Resume only after identifying the cause. A machine reboot or forced termination can leave the last status at `RUNNING`; also check `tmux has-session -t masks52` when interpreting it.

## Reporting and next decision

The report produces six rows covering new-39 and all-52 cohorts, each for D435, L515 and overall. It requires complete frame coverage, reports mean per-frame IoU, precision and recall, empty predictions and approximate 95% scene-bootstrap intervals using 10,000 replicates with seed 0. It does not calculate metrics by pooling every foreground pixel across images.

Review representative successes and failures, both cameras and no-detection cases. Keep the marker attachment issue visible in the interpretation. See [MARKER_AUDIT.md](MARKER_AUDIT.md).

**Current status, December 1:** the original 152-frame predicted-mask results and controlled repeated-seed AnchorD pilot have been reviewed. Depth on the 39 new scenes remains on hold pending a separate broader-evaluation protocol. The expansion scripts do not launch depth estimation. ClearGrasp and qualitative proposal commitments are tracked in [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Local verification

```powershell
py -3.13 -m unittest discover -s code -p test_expansion.py -v
py -3.13 -m unittest discover -s code -p test_acquire_transcg.py -v
```

Preparation reads remote ZIP indexes without downloading the selected image files. Offline tests cover selection, frozen run identity, pilot artifact preservation, acquisition resume and separate cohort reporting. Lab GPU inference completed successfully. The copied result bundle passed local checks for all 1,036 masks, score arithmetic, summaries, intervals and pilot reproduction. Raw reference images remain on the lab machine. `python code/17_analyze_expansion.py` regenerates the additional failure counts, per-scene means and exploratory paired camera contrasts from the saved scores without model inference.
