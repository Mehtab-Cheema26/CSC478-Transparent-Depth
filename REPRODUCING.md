# Current offline checks

Run these from the repository root with the project dependencies installed:

```bash
python code/46_verify_background.py
python code/47_verify_corrected_timing.py
python code/49_verify_report_sources.py
python code/43_verify_transcg_metric_results.py
python code/37_verify_cleargrasp_depth.py
```

The first three verify current background statistics, corrected timing and
report assets without neural inference or overwriting archived receipts.
The report check does not compile LaTeX. NumPy/pandas support background
statistics; the timing verifier additionally uses the project OpenCV helpers.
Depth Pro tables regenerate with `python code/45_analyze_depthpro.py`, which
rewrites its own summary files; preserve originals before regeneration.
No Depth Pro/AnchorD experiment is included.

See [current report source](reports/final_report/README.md),
[background scope](results/background_analysis_v1/README.md),
[timing instructions](METRIC_TIMING_RUN.md) and [submission checks](SUBMISSION_CHECKLIST.md).

---

The earlier verification guide follows. References to legacy results remain
historical and do not supersede current corrected findings.

# Verify and reproduce the saved project

**December 7 corrected supplement:** run `python code/43_verify_transcg_metric_results.py` to verify the [completed corrected L515 metadata and statistical analysis](results/transcg_metric_l515_v1/README.md) without a GPU, raw data or model weights. The [launch guide](METRIC_PILOT_RUN.md) distinguishes full-array lab review from metadata verification. Historical L515 records below are preserved, not silently rescaled or overwritten.

**Read the [confirmed unit audit](TRANSCG_DEPTH_UNITS_AUDIT.md) before inference or physical-distance claims.** Historical L515 decoding is wrong. Existing checks reproduce old records, not correct physical units. `transcg_metric.py` is a separately tested decoder for future corrected runs; do not silently insert it into old identities or overwrite their outputs.

The completed core and December 5 supplements can be checked locally without raw RGB-D files or pretrained weights. New inference needs lab data, fingerprinted priors and a coordinated GPU. Preserve experiment identities and original outputs. All 152 freshly generated diagnostic priors matched the historical cache hashes; this does not certify a new environment for historical AnchorD reruns.

## CPU checks

Python with NumPy, SciPy, pandas, OpenCV, Pillow, Matplotlib and JAX 0.7.1/jaxlib 0.7.1 is sufficient for the offline checks. A recorded Linux GPU environment is in [lab_pip_freeze.txt](results/anchord_pilot_v1/lab_pip_freeze.txt); it is evidence, not a portable Windows installation command.

```bash
python code/23_verify_project.py
python code/35_verify_supplement.py
python code/37_verify_cleargrasp_depth.py
python -m unittest discover -s code -p test_acquire_transcg.py -v
python -m unittest discover -s code -p test_expansion.py -v
python -m unittest discover -s code -p test_overnight.py -v
python -m unittest discover -s code -p test_mask_diagnostics.py -v
python code/test_stats.py
python code/test_anchord_control.py
python code/test_anchord_analysis.py
python -m unittest discover -s code -p test_cleargrasp_masks.py -v
python -m unittest discover -s code -p test_final_checks.py -v
python -m unittest discover -s code -p test_cleargrasp_analysis.py -v
python -m unittest discover -s code -p test_transcg_metric.py -v
```

The first four unittest suites contain 41 tests. The three scripts exercise additional numerical/control assertions; the newer mask/prior suites check the supplementary code. The shell tests use Bash (Git Bash on Windows). Do not use unrestricted discovery to run `test_anchord_one.py`: that older integration smoke needs the actual dataset, AnchorD and model cache.

`35_verify_supplement.py` needs only NumPy and Pillow. It checks all 286 mask PNGs, their input/model/source identities, score arithmetic and split summaries; the 152 prior receipts and historical hash matches; and all timing rows and summary arithmetic. `23_verify_project.py` includes this supplement in the combined check. These verify saved records, not fresh inference or independent pixel rescoring. They read original results without changing them; `--out NEW_JSON_PATH` can save a new receipt.

`37_verify_cleargrasp_depth.py` checks the 4,290 ClearGrasp AnchorD calls, all frame/seed identities, source/input hashes, published mask identities, matching scoring support, empty-mask numerical differences and 4,004 simple-method rows. It regenerates and compares all five numerical analysis CSVs in a temporary directory. It does not rerun the GPU or declare the archived failed per-pixel controls passed. The combined verifier also includes this check.

To inspect regenerated ClearGrasp summaries separately, use a new output folder:

```bash
python code/36_analyze_cleargrasp.py --out results/cleargrasp_analysis_review
```

The default command without `--out` rewrites the published derived summaries. Preserve the original inference ledgers, masks and identity files. Text source fingerprints accept only known LF/CRLF checkout variants; numerical result files keep their original bytes.

## Build the current report

Use [reports/final_report](reports/final_report/README.md) as the paper source.
Copy its `main.tex`, `refs.bib`, `sections/` and `figures/` into the existing
IEEE LaTeX project, retaining its original `ieeeconf.cls` and `preamble.tex`.
Compile at least twice and inspect the PDF's figures, tables, citations and
layout. `python code/49_verify_report_sources.py` checks source references and
assets but does not compile LaTeX.

The superseded Markdown-to-Word/PDF exporter and its drafts have been removed
from the current tree. Earlier versions remain in Git history. Experimental
records and corrected analysis inputs remain unchanged. Complete the
[submission checklist](SUBMISSION_CHECKLIST.md) before submitting the PDF.

## Rebuild the controlled analysis without changing evidence

Copy `results/anchord_pilot_v1/` to a new local directory, for example `results/anchord_controlled/review_copy/`. The analysis script writes `analysis.md` and `paired.csv`, so keep the committed originals intact.

```bash
python code/21_analyze_anchord_pilot.py \
  --run results/anchord_controlled/review_copy \
  --d-results oracle=results/anchord_pilot_v1/d_results/all_oracle.csv \
  gdino_sam2_glass_dilate3=results/lab_predicted/all_gdino_sam2_glass_dilate3.csv \
  gdino_sam2_glass=results/lab_predicted/all_gdino_sam2_glass.csv
```

The existing provenance record must accompany the copy. The script rejects nonfinite metrics and omits D files that do not match their verified file hashes and run inputs. The legacy oracle schema exception is disclosed in [the protocol](controls/anchord_pilot_v1/PROTOCOL.md): it compares reproduced MAE, scored-pixel count, coverage and reference-mask area because that old file has no mask columns.

`code/24_summarize_pilot.py` generates supplementary all-metric, runtime, mask-area and quality plots from the completed records only. These are descriptive summaries; they do not change the frozen primary endpoints or launch inference. Use a new output directory when regenerating them.

## Reuse the lab assets

Known lab project layouts have included `~/csc478` for the depth work and `~/CSC478-Transparent-Depth` / `~/CSC478-Expansion` for the mask work. These names do not establish that the same user account has both datasets and caches. Check the actual machine and paths before running anything.

The controlled depth runner requires:

- Original 152-frame raw sensor depth, reference depth, reference mask and RGB files.
- The original `cache/DA3MONO-LARGE/<scene>_<idx>_<cam>_s1.0.npy` priors.
- Frozen predicted masks already in this repository.
- AnchorD commit `040d835d9b2e78e6778cb71d90ec3d296033874c`, with the passed environment and solver settings.
- `XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"`, JAX x64, and one active writer per output directory.

The older `02b_run_da3.py` uses filenames without `_s1.0`; do not silently relabel or substitute those caches for a run's fingerprinted priors. The current F/G runner never generates missing cache files. A new cache or software environment requires a new identity and control checks.

## Short qualitative export still needed

The command below documents the historical runner. **Do not launch it unchanged for new metric L515 point clouds:** it uses the shared legacy divisor. A corrected export must explicitly record the new decoder and its protocol. Released intrinsics are now under `calibration/transcg/`, but correct input units remain necessary too.

The 3,040-call pilot stored metrics and input identities, not full output depth maps. Reusing the four existing smoke frames and seed 0 gives a declared illustration set. From the actual depth lab checkout, with the existing compatible environment active:

```bash
XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0" \
JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false \
python code/19_anchord_controlled.py \
  --out qualitative_smoke_seed0 \
  --frames controls/pilot_masks/smoke_frames.json --seeds 0 \
  --conditions F G:gdino_sam2_glass_dilate3 G:oracle \
  --data-root PATH_TO_TRANSCG --cache-dir PATH_TO_ORIGINAL_CACHE \
  --device cuda --save-depth
```

This is 12 calls, not a rerun of the full pilot. Confirm the output name is new and no other process uses it. Transfer the complete run identity, inputs, rows and `depth/*.npz`, plus the selected RGB/sensor/reference files and genuine per-camera intrinsics. Recompute the saved metrics before presenting maps; reconstruct point clouds with the supplied calibration. Until those artifacts exist, the corresponding proposal item stays incomplete.

## Fresh environments

Prefer reusing the verified environment. `setup_lab.sh` is for a **new** Python 3.12 Linux/CUDA environment and refuses an existing destination. Its pinned direct requirements are a starting point for reproduction; rerun the full control checks on any newly installed environment before collecting results. Do not install a complete unrelated notebook environment from the recorded `pip freeze` merely to read CSVs.

## Historical commands

`05_run_all_da3.py`, `06_frame_walkthrough.py`, `run_lab.sh` and `run_mask_study.sh` predate seed controls. They are retained to explain earlier Aâ€“E results and historical figures. Do not use their F/G values as a new controlled benchmark or overwrite the original published figures with a different random draw.
