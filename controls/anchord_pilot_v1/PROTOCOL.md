# Repeated-seed AnchorD pilot: agreed protocol (`pilot_v1`)

**When this was recorded.** The conditions and seeds below are the ones proposed in `ANCHORD_CONTROLS.md` at commit `f3de61b`, before the pilot started. The run started on the lab machine on 2026-11-29 at about 16:14 (lab log). The written review agreeing to it was received and this record was written after the start, before any analysis of pilot results. Per-call error lines for early calls had appeared in the progress log. The conditions, seeds and primary comparison did not change.

## Run

| Choice | Value |
|---|---|
| Frames | All 152 in the frozen `manifest.json`, including empty-mask frames |
| Seeds | 0, 1, 2, 3, 4 (fixed regardless of results) |
| Conditions | `F`, `G:gdino_sam2_glass_dilate3` (predicted glass, 3-pixel dilation), `G:oracle` (reference mask), `G:gdino_sam2_glass` (predicted, undilated) |
| Calls | 152 × 5 × 4 = 3,040 |
| Output | `results/anchord_controlled/pilot_v1/` |

Existing masks, manifest and DA3 cache are used unchanged. Depth evaluation on the 39 new scenes is on hold.

## Analysis

- **Primary:** radius-3 G minus F, glass MAE, reported separately for D435 and L515.
- **Secondary (descriptive, no multiple-comparison correction):** oracle G and undilated G minus F; undilated minus radius-3 G; radius-3 minus oracle G; D minus F and D minus G.
- Each frame is averaged over seeds before a 95% bootstrap that resamples scenes. Seeds are not extra scenes or frames.
- Report all five per-seed means, paired differences, per-frame seed spread and depth coverage.
- NaN, infinite or impossible MAE or coverage values stop the analysis, for pilot rows and imported D rows.
- An earlier D file is used only if `22_verify_d_results.py` reproduces every frame from files whose hashes match the pilot's `inputs.json`: frame coverage, mask scores and predicted-mask area, scored pixel count, coverage, and MAE within 0.01 cm. A settings file beside the CSV, if present, must match the mask name and resolution. The CSV, settings file and verification code hashes are recorded. Otherwise those D comparisons are left out and the report says why.
  - *Changed on 2026-11-30, after the pilot finished and before its results were analysed:* `results/lab/all_oracle.csv` was saved before the runner wrote mask columns. For the oracle file only, when all of them are absent, the compared fields are MAE, scored pixel count, coverage and reference glass area. Its use of the reference mask then rests on D being reproduced with that mask on every frame. The record marks this and lists the compared fields.
- Only a complete run is analysed. Failures are investigated and reported.

The two safeguards were added while the pilot was running. They change analysis code only, not F or G inference.

## Environment that passed the control checks

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4080, full resolution (1280 × 720) |
| XLA flags | `--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0` |
| Other settings | `JAX_ENABLE_X64=true`, `XLA_PYTHON_CLIENT_PREALLOCATE=false` |
| Versions | Python 3.12.16, NumPy 1.26.4, JAX and jaxlib 0.7.1, jaxlie 1.5.0, jax_dataclasses 1.6.3, jaxls reported as 0.0.0 |
| AnchorD | commit `040d835d9b2e78e6778cb71d90ec3d296033874c`, no local source changes |

Source hashes, solver settings and the key rule are in `gpu_checks/smoke_20261128_225012/1_reference/identity.json`. The pilot writes its own `identity.json`; after it finishes, its code hashes, AnchorD hashes, solver settings, versions and device must equal these. After completion on 2026-11-30 they were equal. The lab package list, saved after the run, is in [lab_pip_freeze.txt](../../results/anchord_pilot_v1/lab_pip_freeze.txt). Results are in [results/anchord_pilot_v1/](../../results/anchord_pilot_v1/).

## One writer

The runner has no file lock. Start or resume only after `pgrep -af 19_anchord_controlled` shows no process, and never run two copies with the same `--out`. A second copy would append duplicate rows, which the ledger reader rejects. `runlog.jsonl` records every start.

## Archived control reports

`gpu_checks/` holds the passing run from 2026-11-28: reports, launch log (`controls_log.txt`) and each pass's settings, input hashes, rows and run log. In these copies the lab home folder is written as `~`; `rows.csv` duplicates and depth arrays are not included. The original downloaded ZIP, kept outside the repository, has SHA-256 `2a9d5f283967771a60058c2953799fb7a1192c1edc22f3b45164ab849d53e7fc`.
