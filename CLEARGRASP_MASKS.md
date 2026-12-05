# ClearGrasp mask handoff

Status, December 5, 2026: all 286 masks and scores completed on pc07 and locally verified after transfer. Combined IoU is 70.84%, with 15 empty masks; the 113 real-test frames alone have IoU 66.87%. See [CLEARGRASP_MASK_RESULTS.md](CLEARGRASP_MASK_RESULTS.md) for split results, interpretation and verification limits. The required mask and score folders are included on this branch.

Lab update, December 5: the user completed acquisition and verified all 286 frame inputs on pc07. The first inference attempt stopped before generating masks because the pinned processor cache was incomplete. The launcher now runs `33_cache_mask_models.py` to fill missing files at the unchanged model revisions and verify offline processor/weight availability. Existing matching cached files are reused. No dataset redownload or output configuration reset is required.

Use the existing segmentation environment: torch 2.8.0+cu126 and transformers 4.57.1. The runner reuses `11_predict_masks.predict` without modifying it, and uses the same cached DINO/SAM model revisions and loading routine as the verified TransCG diagnostics. No thresholds, prompt or dilation can be changed through this runner.

Frozen settings: prompt `glass`, box threshold 0.30, text threshold 0.25, radius-3 dilation with OpenCV's 7 by 7 elliptical kernel. All masks are full-resolution uint8 single-channel PNGs containing 0 or 255. Empty detections produce an all-zero file.

The existing `cleargrasp_manifest.json` and `code/cleargrasp_data.py` remain unchanged. There are 286 frames across real-test/d415, real-test/d435 and real-val/d435. Use the loader's full frame key to avoid collisions across folders.

## Lab commands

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

## Outputs

- `masks/cleargrasp_glass_dilate3/<frame_key>.png`, for example `cg_real-test_d415_000000007.png`.
- The mask folder's `config.json`, `versions.json` and `mask_receipt.json` record frozen settings, actual versions and PNG hashes.
- `results/predicted_masks/cleargrasp_glass_dilate3/per_frame.csv`, `summary.csv`, `identity.json` and `MASK_QUALITY.md` contain scores and input provenance.
- A limited run puts its reports under `first_N` and does not claim full completion. A subsequent full run verifies/resumes the same masks.

Means are per-frame averages of pixel IoU, precision and recall. Empty predictions are included, with precision/recall zero when appropriate, matching TransCG's scoring convention. Real-val is reported separately from real-test; a combined total is descriptive. These are segmentation scores, not ClearGrasp depth-completion results.

Resume refuses changed settings, code, input hashes or previously recorded PNGs. `--score-only` verifies and scores existing outputs without loading neural networks. No TransCG mask, result, manifest or cache is rewritten.

For the teammate, transfer the full mask folder with its receipts and the score folder. This work does not start D or AnchorD G; those depth runs remain the teammate's responsibility.

## Supplementary checks after the mask batch

December 5 availability update: the user's TransCG data is present, but no original DA3 cache or depth environment was found under the lab home. Follow [DEPTH_CHECKS_SETUP.md](DEPTH_CHECKS_SETUP.md) for an independent setup and separately recorded fresh-cache diagnostic. These tasks do not require waiting for another account's paths. The original-cache instructions below remain useful if that cache is later recovered.

Both supplementary checks are now complete and verified; see [DA3_AND_RUNTIME_RESULTS.md](DA3_AND_RUNTIME_RESULTS.md). The original-cache protocol and subsequent fresh-cache amendment are preserved under `controls/`. The instructions below document reproduction.

Full-pipeline timing needs an environment containing both the original segmentation packages and the recorded DA3/AnchorD dependencies. Do not replace the working mask environment merely to read results. Reuse the depth environment where possible, and verify its versions before inference. The original DA3 weights must already be cached; timing sets Hugging Face offline mode so network downloads do not contaminate runtime.

```bash
python code/31_time_pipeline.py --data-root TRANSCG_ROOT --grounding global --check-data
python -u code/31_time_pipeline.py --data-root TRANSCG_ROOT --grounding global
python -u code/31_time_pipeline.py --data-root TRANSCG_ROOT --grounding anchord
```

`TRANSCG_ROOT` is the directory directly containing sceneN folders. Timing writes separate global/AnchorD reports under `results/pipeline_timing_v1/`. It runs the original four diagnostic frames, not the expanded scenes. Cached masks are used only for comparison after fresh timed inference. Existing masks and priors are not changed.

The standalone check is CPU-only. It needs the **original 152-frame DA3 cache from the controlled pilot**, not the ClearGrasp cache. Ask for that cache location if it is under a different account; do not silently regenerate or relabel it.

```bash
python -u code/32_check_da3_prior.py --data-root TRANSCG_ROOT --cache-dir ORIGINAL_CACHE_ROOT
```

The cache root contains `DA3MONO-LARGE/41_216_1_s1.0.npy` and the other 151 frames. The script verifies every cached prior and reference/sensor input against `results/anchord_pilot_v1/inputs.json` before scoring. Results go to `results/standalone_da3_v1/`.

The standalone report separates sensor-aligned prior error from reference-fitted relative-geometry diagnostics. Reference-fitted errors use evaluation truth in their fit and must never be presented as deployable depth accuracy. Both checks refuse to overwrite existing reports.
