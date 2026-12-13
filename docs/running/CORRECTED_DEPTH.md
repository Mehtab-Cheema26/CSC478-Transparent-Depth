# Corrected TransCG depth experiments

Run commands from the repository root. Results are already recorded; these instructions describe reproduction.

## Corrected L515 pilot

Completed and reviewed December 7, 2026. The [corrected results](../../results/transcg_metric_l515_v1/README.md) supersede the historical L515 physical-unit comparisons. The study used 76 original L515 frames, five fixed seeds and four conditions (F, predicted radius-3 G, predicted radius-0 G, reference-mask G): 1,520 AnchorD calls. It also recomputed global/patchwise methods and standalone prior checks on corrected metre-valued inputs.

The primary AnchorD radius-3 G minus F result is -0.197 cm, 95% whole-scene bootstrap interval [-0.426, +0.016], which is inconclusive. Global D minus C with the radius-3 masks is -1.338 cm [-1.903, -0.827]. The frozen mask setting stays unchanged. All 13 scenes are development scenes, not held-out depth evaluation.

### Verify published metadata without a GPU

```bash
python code/43_verify_transcg_metric_results.py
```

Use NumPy, pandas, SciPy, OpenCV and CPU JAX. This verifies exact coverage, source/input identities, original masks and priors, declared keys, control metadata, paired differences and scene-bootstrap intervals. It checks that the published numerical tables reproduce. It does not independently rescore all full prediction arrays, which remain on the lab; the original lab saved-array review is preserved as evidence.

### Frozen inference and full-array analysis

The [pre-run protocol](https://github.com/Mehtab-Cheema26/CSC478-Transparent-Depth/blob/e2be214e312885d5d0e3cefac657164cba0f17db/controls/transcg_metric_pilot_v1/PROTOCOL.md) is preserved unchanged. Code `41_run_transcg_metric_pilot.py` checks the passing corrected smoke, frozen masks/prior/input hashes and runtime/solver identity. L515 sensor and reference PNGs are divided by 4,000 into metres. Every call uses the declared shared frame/seed key. No model weights, solver weights, prompts or mask files are changed.

Full input bundles and predictions are retained losslessly. Byte shuffling before ZIP compression preserves the original floating-point bits; `metric_pilot_support.read_depth(path)` reconstructs a map. `42_analyze_transcg_metric_pilot.py --run PATH` checks all maps, pixel metrics and both predicted-mask empty controls, then regenerates A/B/C/C2/D/E0/E, standalone prior diagnostics and seed-averaged scene-bootstrap comparisons.

Live output namespace: `results/transcg_metric_pilot_v1/l515_pilot_v1`. Published metadata namespace: `results/transcg_metric_l515_v1`. The published metadata folder intentionally contains no full-array subdirectories. D435 and the 39 additional-scene depth evaluation are outside this rerun.

### Existing lab run and resume

The original complete run is under `~/CSC478-Metric-Pilot/results/transcg_metric_pilot_v1/l515_pilot_v1`, using the existing `~/CSC478-Depth-Checks/venv-depth-checks`, frozen data under `~/CSC478-Expansion/data_expansion_52/transcg`, and verified priors under `~/CSC478-Depth-Checks/cache/da3_standalone_fresh_v1`.

Keep that original lab checkout and its recorded source files intact for resume. Do not pull publication edits into an identified running or completed experiment directory. The [source manifest](../../results/transcg_metric_l515_v1/source_bundle/transfer_manifest.json) preserves the original pre-run file hashes. Canonical inference and analysis sources remain in `code/`; obsolete transfer-package copies are excluded from the current tree. Keep the original lab checkout intact when resuming its identified run.

On that original checkout, the same `bash code/run_metric_pilot.sh` command resumes verified completed units. Do not start a duplicate run merely to read the results.

### A new coordinated lab run

Clone the `transcg-metric-pilot` branch into a separate checkout, point it at the same verified data/cache, and supply a complete passing corrected smoke directory. The published smoke metadata alone cannot substitute for its required full arrays. Defaults in the wrapper refer to the original account's paths; use an explicit smoke path when needed:

```bash
bash code/run_metric_pilot.sh NEW_RUN_NAME /path/to/full/passing/smoke
```

The public wrapper runs directly from the Git checkout; the obsolete private-transfer gate is not part of the current launcher. Recorded inference and analysis modules are unchanged from the run. The wrapper checks for existing GPU compute jobs and estimated storage headroom, then starts the fixed pilot and its checks. It uses a lock and stable run name for resume, refuses changed identities, saves failures and cannot fall back to CPU inference. It deletes no data and downloads no models.

At first launch, allow at least 8 GB estimated account headroom under the announced 30 GB quota. This is an estimate, not a direct quota query. The completed solver calls summed to about 8 hours 20 minutes, excluding output writing, validation and analysis. Runtime varies.

Status: `results/metric_pilot_launch/status.txt`. Metadata handoff: `results/metric_pilot_launch/metadata_handoff.tar.gz`. Large arrays stay separate from the metadata archive.

## Completed smoke validation

Completed and reviewed before the corrected L515 pilot. All three GPU passes completed, totaling 72 AnchorD calls. The original metadata and control report are preserved in [the smoke records](../../results/transcg_metric_smoke_v1/README.md); the [completed L515 pilot](../../results/transcg_metric_l515_v1/README.md) followed this passing gate.

### Scope

The [correction protocol](https://github.com/Mehtab-Cheema26/CSC478-Transparent-Depth/blob/e2be214e312885d5d0e3cefac657164cba0f17db/controls/transcg_metric_v1/PROTOCOL.md) fixes the four existing smoke frames, source/model settings, priors, masks and physical tolerances. `39_run_transcg_metric_smoke.py` explicitly uses the new metric loader, recording its source, camera divisors and actual corrected-array fingerprints in the run identity. It never replaces the historical shared loader. It imports and initializes PyTorch before JAX, matching the account's successful CUDA test.

`40_check_metric_smoke.py` launches three independently identified passes:

1. Four frames, seeds 0 and 1, F/Gpred/Gref: 24 calls.
2. The same 24 units in a fresh process with frame, seed and method order reversed.
3. A stopped/resumed pass: seven units, an intentionally truncated final ledger line, then seventeen remaining units.

Total: **72 AnchorD calls**. It saves complete predicted arrays, corrected sensor/reference arrays, RGB, both masks, the unchanged relative prior and genuine per-camera intrinsics. These include the seed-0 illustration inputs. The corrected L515 pilot, global/standalone recalculation and corrected illustrations are also complete; see [current findings](../../README.md#results).

Checks include exact unit coverage, identical corrected run identities, recorded key rules, empty-mask equivalence, pointwise/MAE tolerances, replay order and resume behavior. Every saved prediction's metrics are recalculated from its pixels. Original tolerances remain 1 mm per pixel, 0.01 cm glass MAE and 1e-6 initialization difference. Failures are recorded, not silently relaxed. A failed control run also gets a package containing the available evidence for review.

### Reproducing the smoke validation

Use a dedicated checkout with the existing depth environment and data/cache paths. The prepared launcher is:

```bash
bash code/run_metric_smoke.sh
```

Run it inside tmux. Progress is written to `results/metric_smoke_launch/status.txt`, with a timestamped log. Output arrays and ledgers stay under `results/transcg_metric_v1/<new_run_name>/`. The handoff archive is stored alongside the launch logs, with its SHA-256 printed. No new model weights, masks, images or priors are downloaded.

The corrected L515 pilot used this passing smoke gate. For a new run, review the new control report before starting the pilot. The launcher does not start a full pilot or publish results. Keep the checkout unchanged while it runs.

### Local verification

```bash
python -m unittest discover -s code -p test_metric_smoke.py -v
python -m unittest discover -s code -p test_transcg_metric.py -v
```

The tests use synthetic arrays and input fixtures. They exercise unit decoding, source/hash rejection, selection/output boundaries, saved-array integrity, metric recomputation and independent pixel/MAE failure modes. A passing local test suite does not establish GPU numerical repeatability; that is what the lab smoke run measures.

Local result: **25 tests passed** (18 smoke/control tests and seven unit/geometry tests). Both command-line help interfaces and Python source syntax were checked. The original inference runner, shared loader, manifests, masks and historical result files were not edited. The completed GPU smoke metadata and passing gate are preserved with the corrected L515 results.
