# Controlled AnchorD runs

**Current unit status:** corrected L515 inference and analysis are complete. Use [the corrected L515 results](../../results/transcg_metric_l515_v1/README.md) and [current findings](../FINDINGS.md). The original pilot tables below retain the historical L515 decoding and do not support current L515 centimetre claims. D435 results and the random-state control record remain relevant. ClearGrasp uses its separate loader.

## Status

| Item | State |
|---|---|
| Random-state control and F/G harness | Implemented |
| Control checks, CPU, quarter resolution | All 14 passed |
| Control checks, lab GPU, full resolution, default XLA settings | Failed: small differences between matching runs |
| Control checks, lab GPU, full resolution, deterministic XLA settings | **All 14 passed** |
| Repeated-seed pilot (152 frames) | **Complete:** 3,040/3,040 calls; [results](#pilot-results), [protocol](https://github.com/Mehtab-Cheema26/CSC478-Transparent-Depth/blob/e2be214e312885d5d0e3cefac657164cba0f17db/controls/anchord_pilot_v1/PROTOCOL.md), [files](../../results/anchord_pilot_v1) |
| Depth evaluation on the 39 new scenes | On hold |
| ClearGrasp control checks, CPU, quarter resolution | All 8 passed |
| ClearGrasp control checks, lab GPU, full resolution, deterministic XLA settings | 5/8 passed; one frame missed the pixel tolerance, MAE within tolerance ([details](#cleargrasp)) |
| ClearGrasp F, G with predicted masks, G with reference masks, seeds 0–4 (286 frames each) | **Complete:** 1,430/1,430 calls per run; [results](../../results/cleargrasp_results/README.md), [files](../../results/cleargrasp_anchord) |

The pilot supersedes earlier single-run comparisons involving F or G. The original result files are unchanged. A–E were not rerun.

## Pilot results

The L515 columns in this historical section are superseded by the corrected-unit analysis linked above; do not reuse the old improvement claim.

Glass MAE in cm, mean over 152 frames' seed averages (76 per camera, 13 scenes). Lower is better. D is deterministic and comes from the earlier runs, verified against this run's inputs.

| Method and mask | D435 | L515 |
|---|---:|---:|
| F (no mask) | 2.39 | 15.07 |
| G, predicted, radius 3 | 3.83 | 13.53 |
| G, predicted, radius 0 | 3.73 | 13.40 |
| G, reference mask | 4.95 | 14.89 |
| D, predicted, radius 3 | 1.67 | 15.34 |
| D, reference mask | 2.70 | 11.99 |

**Primary comparison, radius-3 G minus F** (95% scene-bootstrap interval; negative favors G):

| Camera | Difference (cm) | Seed means, seeds 0–4 | Scenes favoring G | Frames favoring G |
|---|---:|---|---:|---:|
| D435 | +1.44 [+0.77, +2.25] | +1.52, +1.40, +1.50, +1.41, +1.36 | 0/13 | 7/76 |
| L515 | −1.55 [−2.50, −0.73] | −1.60, −1.41, −1.34, −1.95, −1.44 | 10/13 | 46/76 |

**Secondary comparisons** (descriptive, no multiple-comparison correction):

| Comparison (cm) | D435 | L515 |
|---|---:|---:|
| Reference-mask G − F | +2.55 [+1.76, +3.37] | −0.19 [−2.63, +2.68] |
| Radius-0 G − radius-3 G | −0.10 [−0.17, −0.04] | −0.13 [−0.53, +0.26] |
| Radius-3 G − reference-mask G | −1.12 [−1.63, −0.67] | −1.36 [−3.67, +0.42] |
| Radius-3 D − F | −0.72 [−1.13, −0.29] | +0.27 [−1.04, +1.61] |
| Radius-3 D − radius-3 G | −2.16 [−2.77, −1.60] | +1.82 [+0.46, +3.22] |
| Reference-mask D − F | +0.31 [−0.11, +0.71] | −3.08 [−4.71, −1.57] |
| Reference-mask D − reference-mask G | −2.25 [−2.79, −1.70] | −2.89 [−4.80, −1.16] |

All conditions had 100% depth coverage on every frame, and every condition was scored on the same pixels. The median per-frame standard deviation of radius-3 G minus F over seeds was 0.33 cm on D435 and 2.23 cm on L515, so single-seed values of individual L515 frames are unreliable.

**Reading.**

- With predicted masks, hiding sensor depth from AnchorD raised glass error on D435 and lowered it on L515. The sign was the same for all five seeds on both cameras.
- On L515, the predicted-mask variant improves over F. Reference-mask G minus F is −0.19 cm [−2.63, 2.68], and predicted radius-3 G minus reference G is −1.36 cm [−3.67, 0.42]. Both intervals include zero. Neither superiority over reference masks nor the mechanism of the gain is established; an inconclusive interval is not proof of no effect. Matching keys need not give equal initialization when sampling pools differ.
- Undilated G is 0.10 cm better than radius-3 G on D435 [0.04, 0.17]; their L515 difference is inconclusive. These are secondary comparisons.
- On D435, radius-3 D had lower error than F and than radius-3 G. On L515 with predicted masks, radius-3 G had lower error than radius-3 D, and D showed no clear difference from F. With reference masks, D had lower error than reference-mask G on both cameras.
- These are 13 pilot scenes from one dataset. They do not establish the result for other scenes.

## AnchorD randomness

AnchorD commit `040d835d9b2e78e6778cb71d90ec3d296033874c`, with no local changes to its source in the CPU environment.

- The solver has a JAX key, `rng`, which defaults to `PRNGKey(1337)` (`anchord.py`, line 62).
- `_create_initial_guess` splits it on every call (`anchord.py`, lines 286–287).
- `compute_s_b_sampled` (`utils.py`, lines 71–106) uses the subkey to draw 64 pixels, without replacement, where both sensor and monocular depth are finite. A least-squares fit on them gives the initial scale and bias.

A result therefore depends on how many calls the same solver made before it. Seeding NumPy does not affect this key. `05_run_all_da3.py` called F then G on each frame in the oracle run, and only G in the predicted-mask runs (`--skip-f`).

CPU environment: Python 3.12.10, NumPy 1.26.4, JAX and jaxlib 0.7.1 with `JAX_ENABLE_X64=true`, jaxlie 1.5.0, jax_dataclasses 1.6.3. Solver settings: patch size 64; sensor, MDE and slope weights 0.5, 2.5 and 1.0; unary and slope Huber deltas 0.002 and 0.01; patch slope multiplier 1.0; Gaussian sigma 64; default jaxls solve settings (conjugate gradient, at most 100 iterations). Every run writes these, with the AnchorD source hashes, to its `identity.json`, so the lab values are recorded by the lab run itself.

## Control

Before **every** call, the harness sets

`solver.rng = fold_in(fold_in(fold_in(PRNGKey(seed), scene), idx), cam)`

The key depends on the repeat seed and frame only, so all conditions share it for a given frame and seed. It uses no Python `hash()`. A call fails if the solver does not consume the key.

Ordinary F is unchanged: it initializes from all valid sensor pixels. When a mask removes pixels, G has a different pool, so the same key does not select the same pixels. That is part of the real F/G difference being measured. Forcing a shared initialization would be a separate, modified method and is not done here.

| File | Purpose |
|---|---|
| `code/anchord_control.py` | Keys, inputs, input fingerprints, depth comparison, resume ledger |
| `code/19_anchord_controlled.py` | Runner for any frame list, seeds and conditions (F, `G:oracle`, `G:<mask folder>`) |
| `code/20_check_anchord_controls.py` | Control checks; writes `report.md` and `report.json` |
| `code/21_analyze_anchord_pilot.py` | Paired, per-camera analysis of a complete run, with per-seed means and depth coverage |
| `code/22_verify_d_results.py` | Recalculates earlier D results from the run's inputs before they may be compared |
| `code/run_anchord_controls.sh`, `code/pack_anchord_controls.py`, `code/check_anchord_files.py` | Lab launch script, its package and its file preflight |
| `code/test_anchord_control.py`, `code/test_anchord_analysis.py` | CPU logic tests with a stand-in solver and made-up rows |

`05_run_all_da3.py`, the manifests, the masks and earlier results are unchanged. The runner reads the existing DA3 cache and never creates predictions. Sensor preprocessing and scoring match `05_run_all_da3.py`: sensor values outside (0, 20) m are missing, and errors are scored on reference glass pixels with valid reference depth.

Each result row records frame, seed, condition, key, initial scale and bias, shape, dtype, NaN-position hash and byte hash of both inputs, mask scores, coverage, metrics and runtime. `identity.json` fingerprints the frames, input files, code, AnchorD source, solver settings, versions and device. A resume is refused if any of these differ. A line cut off mid-write is dropped; duplicate rows are an error. A failed call is written to `failures.jsonl` and stops the run, so a frame cannot be silently skipped.

## Control checks

Tolerances were set in code before any controlled run: 1 mm for the largest per-pixel depth difference, 0.01 cm for glass MAE and 1e-6 for initial scale and bias. NaN positions and keys must match exactly. Full depth arrays are compared. Each pass is a separate process. The 14 empty cases run only if all smoke checks pass.

### CPU results, scale 0.25

These test the harness. Quarter-resolution errors are not performance results.

| Check | Result |
|---|---|
| One key per frame and seed, shared by all conditions, matching the declared rule | Pass, 8 keys |
| Changing the seed changes the initial estimate | Pass, 16/16 |
| Empty smoke cases: F and G inputs equal in shape, dtype, NaN positions and bytes | Pass, 8/8 |
| Empty smoke cases: F and G depth match | Pass, 8/8 |
| Nonempty smoke cases: the mask changes the sensor input | Pass, 6/6 |
| Repeat in a fresh process | Pass, 16/16 |
| Method order reversed | Pass, 16/16 |
| Frame order reversed | Pass, 16/16 |
| Seed order reversed | Pass, 32/32 |
| Resume after 5 units and a truncated line | Pass, remaining 11 run |
| Resumed results match the uninterrupted run | Pass, 16/16 |
| All 14 empty cases: F and G inputs equal | Pass, 56/56 |
| All 14 empty cases: F and G depth match | Pass, 56/56 |
| A different frame list gives the same results for shared units | Pass, 12/12 |

The largest measured depth and MAE differences in matching checks were zero. On the empty cases, F, radius-3 G and radius-0 G are also three successive calls with identical inputs in one process.

As a diagnostic, leaving the key uncontrolled gave empty-mask F and G a largest per-pixel difference of 287.8 mm, so the checks can detect the original problem. With control, seeds still matter: on scene 98, viewpoint 0, D435, F's quarter-resolution MAE was 2.57 cm with seed 0 and 3.14 cm with seed 1. This is why the pilot uses repeated seeds.

Median time per call on this CPU at quarter resolution was 0.6 s, excluding each process's first call. This does not predict GPU time at full resolution.

### Lab GPU, full resolution

NVIDIA GeForce RTX 4080, JAX and jaxlib 0.7.1, Python 3.12.16, the same AnchorD commit with no local source changes. Both runs below used identical Python code and the same tolerances. An earlier attempt stopped before any inference because of a wrong data path.

**Default XLA settings: failed.** Keys, seed control, empty-mask input equality, real input changes and resume bookkeeping passed. Output matching failed:

| Check | Units matching | Worst pixel diff (mm) | Worst MAE diff (cm) |
|---|---|---:|---:|
| Empty smoke cases, F against G | 4/8 | 8.80 | 0.0036 |
| Repeat in a fresh process | 12/16 | 3.10 | 0.0009 |
| Method order reversed | 13/16 | 9.52 | 0.0271 |
| Frame order reversed | 12/16 | 3.89 | 0.0028 |
| Seed order reversed | 23/32 | 8.80 | 0.0304 |
| Resumed against uninterrupted | 13/16 | 2.45 | 0.0025 |

The 14 empty cases were not run because a smoke check had failed. Across the 96 repeat comparisons, keys, initial scale and bias, and both input hashes matched exactly, yet no MAE matched exactly (median difference 0.00015 cm). A repeat in the same order also differed. This points to nondeterministic GPU execution rather than random state or call order.

**Deterministic XLA settings: passed.** The only change was

`XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"`

([OpenXLA determinism](https://openxla.org/xla/determinism)). All 14 checks passed, including 56/56 comparisons across the 14 empty cases. Every matching comparison had zero measured depth and MAE difference, and all 96 repeat MAEs were exactly equal. All 228 calls completed with no failures. The two flags were changed together, so their separate effects are unknown. With the key left uncontrolled, empty-mask F and G still differed by up to 3,128 mm at a pixel.

The launch script now sets these flags by default:

```bash
cd ~/csc478
unzip -o lab_controls.zip && bash lab_controls/run_anchord_controls.sh
bash lab_controls/run_anchord_controls.sh status
```

**Timing.** With deterministic settings, calls had a median of 15.5 s and a mean of 14.9 s (10th to 90th percentile 8.3 to 22.5 s; mean 10.7 s on D435 frames and 17.8 s on L515 frames). The median with default settings was 2.5 s. Other GPU load was not recorded.

**Seed sensitivity at full resolution.** Changing only the seed changed glass MAE by more than 2 cm in 9 of the 16 smoke frame and condition pairs (on the empty frames, F and radius-3 and radius-0 G repeat one another). These are four diagnostic frames and two seeds, not performance estimates.

| Frame and condition | MAE, seed 0 (cm) | MAE, seed 1 (cm) |
|---|---:|---:|
| 41_216_2, oracle G | 6.01 | 26.02 |
| 94_90_2, F | 27.22 | 14.93 |
| 41_216_2, F | 15.02 | 17.96 |
| 41_216_1, radius-3 G | 5.69 | 3.05 |

Earlier single-run F and G values can therefore differ substantially from another draw.

## Repeated-seed protocol

The [protocol record](https://github.com/Mehtab-Cheema26/CSC478-Transparent-Depth/blob/e2be214e312885d5d0e3cefac657164cba0f17db/controls/anchord_pilot_v1/PROTOCOL.md) has the agreed choices, analysis rules, environment, when it was recorded and the archived GPU check reports.

| Choice | Value |
|---|---|
| Frames | All 152 in the frozen `manifest.json`, including empty-mask frames |
| Seeds | 0, 1, 2, 3, 4 |
| Conditions | `F`, `G:gdino_sam2_glass_dilate3` (primary), `G:oracle`, `G:gdino_sam2_glass` (secondary) |
| Calls | 152 × 5 × 4 = 3,040 |
| Primary comparison | Radius-3 G minus F, glass MAE, D435 and L515 separately |
| Secondary | Oracle G and radius-0 G minus F; radius-0 minus radius-3 G; radius-3 minus oracle G; D minus F and D minus G using the existing deterministic D results |

- Each frame is averaged over seeds, then a 95% bootstrap interval resamples scenes (13 per camera at most). Seeds are not additional scenes or frames.
- The interval describes uncertainty over scenes. Seed variation is reported beside it as the range of per-seed mean differences and the median per-frame standard deviation over seeds.
- Scene and frame counts favoring each side are reported. Secondary intervals are descriptive, with no multiple-comparison correction.
- Seeds are not added, removed or replaced after seeing results. Only complete runs are analyzed. Any failure is investigated and reported.
- All five per-seed means, paired differences and depth coverage are reported. Non-finite values stop the analysis.
- Seeds 0 and 1 also appear in the control checks. The seed list is fixed regardless of results.

At the measured mean of 14.9 s per call, 3,040 calls take about 12.6 hours plus loading. The control frames are not a representative sample, so treat this as approximate. Without the radius-0 condition it would be 2,280 calls, about 9.4 hours. No depth arrays are saved, so disk use is a few megabytes.

Five seeds is a starting proposal. The control frames are too few to show how many seeds are enough. The analysis reports the spread across seeds, which should be read beside every interval.

### Commands

Use the same inference code, AnchorD version and XLA flags that passed. Before starting or resuming, `pgrep -af 19_anchord_controlled` must show no process.

```bash
cd ~/csc478 && source venv/bin/activate && cd lab_controls/code
XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0" \
JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false nohup python 19_anchord_controlled.py \
  --out pilot_v1 --seeds 0,1,2,3,4 \
  --conditions F G:gdino_sam2_glass_dilate3 G:oracle G:gdino_sam2_glass \
  --data-root ~/csc478/transcg-data/transcg --cache-dir ~/csc478/cache --device cuda \
  >> ~/csc478/lab_controls/pilot_v1.log 2>&1 &
```

Progress: `tail -n 3 ~/csc478/lab_controls/pilot_v1.log`. To resume after an interruption, rerun the same command. Results are in `lab_controls/results/anchord_controlled/pilot_v1/`.

After the run finishes, check the earlier D files where the data and DA3 cache are (CPU only). Run this from a separate copy of this branch, not from the folder the pilot is running in. `RUN` is the `pilot_v1` result folder, `PRED` holds the predicted-mask CSVs from `predicted_results.zip`, and `ORACLE` is `results/lab/all_oracle.csv`:

```bash
python 22_verify_d_results.py --run RUN --data-root DATA --cache-dir CACHE \
  --d-results oracle=ORACLE \
  gdino_sam2_glass_dilate3=PRED/all_gdino_sam2_glass_dilate3.csv \
  gdino_sam2_glass=PRED/all_gdino_sam2_glass.csv
```

It writes `RUN/d_provenance.json`, with the source file hashes. Then, from `code/` in a checkout (the lab package does not contain the updated analysis):

```bash
python 21_analyze_anchord_pilot.py --run RUN \
  --d-results oracle=ORACLE \
  gdino_sam2_glass_dilate3=PRED/all_gdino_sam2_glass_dilate3.csv \
  gdino_sam2_glass=PRED/all_gdino_sam2_glass.csv
```

A D file that is not verified is left out of the comparisons, and the report says why. On quarter-resolution CPU data (4 frames), files made by `05_run_all_da3.py` for all three masks verified, while undilated results relabelled as radius 3 and a changed DA3 cache file were rejected. On 2026-11-30 the three full-resolution lab files were each reproduced on 152/152 frames.

## ClearGrasp

`26_cleargrasp_anchord.py` applies the same key rule and ledger to the 286 real ClearGrasp frames (scene = folder number, idx = image number, cam = 415 or 435). `27_check_cleargrasp_controls.py` runs eight checks on four fixed frames (two D415, two D435), seeds 0 and 1, conditions F, empty-mask G and reference-mask G, each pass in a separate process.

**CPU, quarter resolution: all 8 passed** (worst pixel difference 0.016 mm, worst MAE difference 0.000025 cm).

**Lab GPU, full resolution, deterministic XLA flags (2026-12-04): 5 of 8 passed.** Keys, seed control, empty-mask input equality, empty-mask F against G and real input changes passed with zero difference. The three repeat checks failed on a single frame and seed:

| Check | Units matching | Worst pixel diff (mm) | Worst MAE diff (cm) |
|---|---|---:|---:|
| Repeat in a fresh process, frames and methods reversed | 21/24 | 4.87 | 0.0040 |
| Seed order reversed | 23/24 | 4.91 | 0.0040 |
| Resumed against uninterrupted | 21/24 | 4.91 | 0.0040 |

All seven failing comparisons are `cg_real-test_d435_000000000`, seed 1 (F, empty G and reference G). Their keys, initial scale and bias, and NaN positions matched exactly. Pixel differences reached 1.5 mm (F) and 4.9 mm (reference G), above the 1 mm pixel tolerance, while glass MAE differed by at most 0.004 cm, within the 0.01 cm MAE tolerance. All other units (three frames, both seeds) matched exactly. Empty-mask G still equalled F within each run, so the F/G pairing is unaffected. This is unexplained residual GPU nondeterminism at 1280x720; the same flags gave exact repeats on TransCG.

**Results.** See [results/cleargrasp_results/README.md](../../results/cleargrasp_results/README.md), made by `code/36_analyze_cleargrasp.py`.

**Decision.** The F run (seeds 0–4) was started with this failure recorded. Tolerances were not changed. The largest observed control MAE difference was approximately 0.00401 cm, below the declared 0.01-cm tolerance; this does not bound numerical error in every full-run call or make the per-pixel controls pass. Review of all 75 actual empty predicted-mask seed pairs found matching inputs and initialization, with maximum MAE difference 0.00949 cm per call and 0.0020 cm after seed averaging. Both are below the MAE tolerance, but neither establishes pixel-identical repeatability. See the [independent record review](../../results/cleargrasp_results/REVIEW.json).

## Limits

- Exact GPU repeatability was shown on one RTX 4080 with the software versions and XLA flags above. Another GPU or version needs its own check.
- The performance results cover the 152-frame pilot only. The pilot took a median of 14.8 s per call (mean 15.8 s, 13.3 hours of calls in total).
- Matched keys control repeatability. They do not make F and G sample the same pixels when their inputs differ.
- The two empty smoke frames were chosen for their large earlier discrepancy and are diagnostic, not a performance sample.
