# ClearGrasp masks

Run commands from the repository root. Results are already recorded; these instructions describe reproduction.

## Results

Completed December 5, 2026 on an NVIDIA GeForce RTX 4080, dh2020pc07. All 286 masks, per-frame scores, configuration and provenance files are included on `cleargrasp`.

This evaluates our predicted segmentation masks on the ClearGrasp dataset. It does not run the ClearGrasp depth-completion network and does not establish a depth improvement from masking.

### Frozen setup

The unchanged `cleargrasp_manifest.json` fixes 286 real images: 90 real-test/d415, 23 real-test/d435 and 173 real-val/d435. No ClearGrasp scores were used to choose settings. Reused the TransCG predictor and settings: prompt `glass`, box threshold 0.30, text threshold 0.25, radius-3 dilation with a 7 by 7 elliptical kernel, Grounding DINO Tiny and SAM 2.1 Hiera Small. Model revisions match the frozen TransCG revisions; torch is 2.8.0+cu126 and transformers 4.57.1. No additional model training or retuning was performed.

Each prediction is a full-image-size, single-channel PNG with 0 for background and 255 for the selected region. Empty predictions remain all-black files. Full keys distinguish repeated image numbers across folders.

### Results

Each value is the mean of per-frame scores against ClearGrasp's released object masks. Empty outputs are included. The all-images aggregate mixes test and validation and is descriptive; the real-test-only row is computed from the unrounded per-frame CSV.

| Split | Camera | Frames | IoU | Precision | Recall | Empty |
|---|---|---:|---:|---:|---:|---:|
| real-test | d415 | 90 | 74.63% | 79.92% | 87.87% | 3 |
| real-test | d435 | 23 | 36.50% | 45.18% | 48.21% | 8 |
| real-test combined | both | 113 | 66.87% | 72.85% | 79.80% | 11 |
| real-val | d435 | 173 | 73.43% | 79.05% | 85.87% | 4 |
| all images, descriptive | both | 286 | 70.84% | 76.60% | 83.47% | 15 |

The overall empty fraction is 15/286 = 5.24%; test-only is 11/113 = 9.73%. The real-test/d435 subgroup has 8/23 = 34.78% empty outputs, compared with 3/90 = 3.33% for real-test/d415 and 4/173 = 2.31% for real-val/d435.

### Interpretation and limits

The mask settings selected on TransCG transfer to these ClearGrasp images without retuning. Mean overlap is higher than the TransCG development result (43.43%) and additional-scene result (34.58%), but this is a comparison of different image sets, resolutions and reference conventions, not a paired algorithmic improvement. Do not report all 286 as test frames.

Performance is uneven. The 23-frame real-test/d435 group is much weaker than the other two groups. Since the scene/image composition also differs, these summaries do not isolate a causal camera effect. In particular, real-val/d435 performs substantially better than real-test/d435 despite using the same camera label.

The 15 empty outputs have not been traced to a particular pipeline stage. The earlier TransCG diagnosis does not establish their cause. Nonempty outputs can also be wrong; at least one nonempty prediction has zero IoU. Segmentation overlap does not guarantee useful sensor exclusion or better depth. The subsequent [ClearGrasp depth comparisons](../../results/cleargrasp_results/README.md), reviewed December 6, show no mean AnchorD benefit from masking in the three folders.

### Files and verification

- [Masks and receipts](../../masks/cleargrasp_glass_dilate3): all 286 PNGs, config, model versions and per-mask hashes/input identities.
- [Per-frame scores](../../results/predicted_masks/cleargrasp_glass_dilate3/per_frame.csv), [group means](../../results/predicted_masks/cleargrasp_glass_dilate3/summary.csv), [lab report](../../results/predicted_masks/cleargrasp_glass_dilate3/MASK_QUALITY.md) and [run identity](../../results/predicted_masks/cleargrasp_glass_dilate3/identity.json).
- [Local review receipt](../../results/predicted_masks/cleargrasp_glass_dilate3/review.json), including the unrounded test-only aggregate and archive hash.
- [Run and handoff instructions](CLEARGRASP.md).

The lab verified all selected RGB/depth/reference/mask files against the frozen manifest before scoring. After transfer, local review checked all PNG names, dimensions, encoding, hashes and areas; original input/code identities; actual model revisions/software versions; metric arithmetic; and all summary means. Two selected masks were also viewed. This review did not rerun the neural models or independently rescore against locally downloaded reference masks.

The transferred archive SHA-256 is `c88a82b079e280befa34275176e660ab6f7b969bd8a78fe4876f76c2cf877645`.

The subsequent [full-pipeline timing and standalone DA3 assessment](../results/DA3_RUNTIME.md) are complete in a separate depth environment. All 152 regenerated priors match their historical hashes. ClearGrasp depth results are now [published and reviewed](../../results/cleargrasp_results/README.md), with separate test/validation reporting and numerical-repeatability caveats. Existing TransCG masks, priors and results remain unchanged.

## Generation and verification

Status, December 5, 2026: all 286 masks and scores completed on pc07 and locally verified after transfer. Combined IoU is 70.84%, with 15 empty masks; the 113 real-test frames alone have IoU 66.87%. See [CLEARGRASP_MASK_RESULTS.md](CLEARGRASP.md) for split results, interpretation and verification limits. The required mask and score folders are included on this branch.

Use the existing segmentation environment: torch 2.8.0+cu126 and transformers 4.57.1. The runner reuses `11_predict_masks.predict` without modifying it, and uses the same cached DINO/SAM model revisions and loading routine as the verified TransCG diagnostics. No thresholds, prompt or dilation can be changed through this runner.

Frozen settings: prompt `glass`, box threshold 0.30, text threshold 0.25, radius-3 dilation with OpenCV's 7 by 7 elliptical kernel. All masks are full-resolution uint8 single-channel PNGs containing 0 or 255. Empty detections produce an all-zero file.

The existing `cleargrasp_manifest.json` and `code/cleargrasp_data.py` remain unchanged. There are 286 frames across real-test/d415, real-test/d435 and real-val/d435. Use the loader's full frame key to avoid collisions across folders.

### Lab commands

Run only on a coordinated GPU with working CUDA. On December 5, pc03 had a system driver/library mismatch; pc07 reported a working RTX 4080. The commands below use the existing environment in the shared home directory and a separate checkout.

```bash
cd "$HOME"
git clone --branch cleargrasp --single-branch \
  https://github.com/Mehtab-Cheema26/CSC478-Transparent-Depth.git CSC478-ClearGrasp
cd "$HOME/CSC478-ClearGrasp"
source "$HOME/CSC478-Transparent-Depth/venv/bin/activate"
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

If this checkout already exists, use it and `git pull --ff-only` after confirming it has no uncommitted work. Do not replace the original checkout or environment.

If a verified existing dataset is available, pass its root to the mask commands and skip acquisition. Otherwise:

```bash
python -u code/30_acquire_cleargrasp.py
python -u code/29_cleargrasp_masks.py --data-root data_cleargrasp --check-data
python -u code/29_cleargrasp_masks.py --data-root data_cleargrasp --limit 2
python -u code/29_cleargrasp_masks.py --data-root data_cleargrasp
```

For the full sequence in an unattended tmux session:

```bash
tmux new-session -d -s cleargrasp_masks "bash '$HOME/CSC478-ClearGrasp/code/run_cleargrasp_masks.sh'"
cat results/cleargrasp_launch/status.txt
```

The launcher stops on any error. It packages the verified mask and score folders as `results/cleargrasp_masks_handoff.tar.gz` after all 286 complete. It does not run depth inference. To reuse data elsewhere, pass the existing root as the launcher's first argument.

The acquisition script checks the supplied archive SHA-256 and extracts only the 1,147 manifest image/depth/mask/calibration files. It reuses existing matching data, rejects changed files, and never regenerates the frozen manifest. Approximate archive size is 1.81 GB before extraction. Extraction and acquisition consume disk space, so check the home quota first if space is tight.

### Outputs

- `masks/cleargrasp_glass_dilate3/<frame_key>.png`, for example `cg_real-test_d415_000000007.png`.
- The mask folder's `config.json`, `versions.json` and `mask_receipt.json` record frozen settings, actual versions and PNG hashes.
- `results/predicted_masks/cleargrasp_glass_dilate3/per_frame.csv`, `summary.csv`, `identity.json` and `MASK_QUALITY.md` contain scores and input provenance.
- A limited run puts its reports under `first_N` and does not claim full completion. A subsequent full run verifies/resumes the same masks.

Means are per-frame averages of pixel IoU, precision and recall. Empty predictions are included, with precision/recall zero when appropriate, matching TransCG's scoring convention. Real-val is reported separately from real-test; a combined total is descriptive. These are segmentation scores, not ClearGrasp depth-completion results.

Resume refuses changed settings, code, input hashes or previously recorded PNGs. `--score-only` verifies and scores existing outputs without loading neural networks. No TransCG mask, result, manifest or cache is rewritten.

For corrected pipeline timing, see [timing reproduction](../running/TIMING.md). For the completed standalone prior checks, see [DA3 diagnostics](../results/DA3_RUNTIME.md).
