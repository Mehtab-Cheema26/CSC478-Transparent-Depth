# Controlled AnchorD runs

## Status

| Item | State |
|---|---|
| Random-state control and F/G harness | Implemented |
| Control checks, CPU, quarter resolution | All 14 passed |
| Control checks, lab GPU, full resolution, default XLA settings | Failed: small differences between matching runs |
| Control checks, lab GPU, full resolution, deterministic XLA settings | **All 14 passed** |
| Repeated-seed pilot (152 frames) | **Proposed, not run.** Needs agreement on the protocol below |
| Depth evaluation on the 39 new scenes | On hold |

Earlier comparisons involving F or G remain provisional. The original result files are unchanged. A–E were not rerun.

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
| `code/21_analyze_anchord_pilot.py` | Paired, per-camera analysis of a complete run |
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

## Proposed repeated-seed protocol

To be agreed and frozen before any pilot result is produced.

| Choice | Proposal |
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
- Seeds 0 and 1 also appear in the control checks. The seed list should be agreed without regard to those errors.

At the measured mean of 14.9 s per call, 3,040 calls take about 12.6 hours plus loading. The control frames are not a representative sample, so treat this as approximate. Without the radius-0 condition it would be 2,280 calls, about 9.4 hours. No depth arrays are saved, so disk use is a few megabytes.

Five seeds is a starting proposal. The control frames are too few to show how many seeds are enough. The analysis reports the spread across seeds, which should be read beside every interval.

### Commands

Run only after the table above is agreed, with the same code, AnchorD version and XLA flags that passed.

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

Analysis, from `code/` in a checkout or the lab package, where `PRED` is the folder of predicted-mask result CSVs from `predicted_results.zip` and `ORACLE` is the path to `results/lab/all_oracle.csv` from this repository:

```bash
python 21_analyze_anchord_pilot.py --run ../results/anchord_controlled/pilot_v1 \
  --d-results oracle=ORACLE \
  gdino_sam2_glass_dilate3=PRED/all_gdino_sam2_glass_dilate3.csv \
  gdino_sam2_glass=PRED/all_gdino_sam2_glass.csv
```

D is taken from the earlier runs, so the DA3 cache must be the one those runs used.

## Limits

- Exact GPU repeatability was shown on one RTX 4080 with the software versions and XLA flags above. Another GPU or version needs its own check.
- No full-resolution performance result exists until the pilot is run.
- Matched keys control repeatability. They do not make F and G sample the same pixels when their inputs differ.
- The two empty smoke frames were chosen for their large earlier discrepancy and are diagnostic, not a performance sample.
