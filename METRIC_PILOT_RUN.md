# Corrected L515 pilot: results and reproduction

Completed and reviewed December 7, 2026. The [corrected results](results/transcg_metric_l515_v1/README.md) supersede the historical L515 physical-unit comparisons. The study used 76 original L515 frames, five fixed seeds and four conditions (F, predicted radius-3 G, predicted radius-0 G, reference-mask G): 1,520 AnchorD calls. It also recomputed global/patchwise methods and standalone prior checks on corrected metre-valued inputs.

The primary AnchorD radius-3 G minus F result is -0.197 cm, 95% whole-scene bootstrap interval [-0.426, +0.016], which is inconclusive. Global D minus C with the radius-3 masks is -1.338 cm [-1.903, -0.827]. The frozen mask setting stays unchanged. All 13 scenes are development scenes, not held-out depth evaluation.

## Verify published metadata without a GPU

```bash
python code/43_verify_transcg_metric_results.py
```

Use NumPy, pandas, SciPy, OpenCV and CPU JAX. This verifies exact coverage, source/input identities, original masks and priors, declared keys, control metadata, paired differences and scene-bootstrap intervals. It checks that the published numerical tables reproduce. It does not independently rescore all full prediction arrays, which remain on the lab; the original lab saved-array review is preserved as evidence.

## Frozen inference and full-array analysis

The [pre-run protocol](controls/transcg_metric_pilot_v1/PROTOCOL.md) is preserved unchanged. Code `41_run_transcg_metric_pilot.py` checks the passing corrected smoke, frozen masks/prior/input hashes and runtime/solver identity. L515 sensor and reference PNGs are divided by 4,000 into metres. Every call uses the declared shared frame/seed key. No model weights, solver weights, prompts or mask files are changed.

Full input bundles and predictions are retained losslessly. Byte shuffling before ZIP compression preserves the original floating-point bits; `metric_pilot_support.read_depth(path)` reconstructs a map. `42_analyze_transcg_metric_pilot.py --run PATH` checks all maps, pixel metrics and both predicted-mask empty controls, then regenerates A/B/C/C2/D/E0/E, standalone prior diagnostics and seed-averaged scene-bootstrap comparisons.

Live output namespace: `results/transcg_metric_pilot_v1/l515_pilot_v1`. Published metadata namespace: `results/transcg_metric_l515_v1`. The published metadata folder intentionally contains no full-array subdirectories. D435 and the 39 additional-scene depth evaluation are outside this rerun.

## Existing lab run and resume

The original complete run is under `~/CSC478-Metric-Pilot/results/transcg_metric_pilot_v1/l515_pilot_v1`, using the existing `~/CSC478-Depth-Checks/venv-depth-checks`, frozen data under `~/CSC478-Expansion/data_expansion_52/transcg`, and verified priors under `~/CSC478-Depth-Checks/cache/da3_standalone_fresh_v1`.

Keep that original lab checkout and its recorded source files intact for resume. Do not pull publication edits into an identified running or completed experiment directory. The original private-transfer manifest and all ten original transfer files are preserved under [source_bundle](results/transcg_metric_l515_v1/source_bundle/transfer_manifest.json), including the original wrapper and preparation guide. Their historical pending-publication statements describe the time they were collected.

On that original checkout, the same `bash code/run_metric_pilot.sh` command resumes verified completed units. Do not start a duplicate run merely to read the results.

## A new coordinated lab run

Clone the `transcg-metric-pilot` branch into a separate checkout, point it at the same verified data/cache, and supply a complete passing corrected smoke directory. The published smoke metadata alone cannot substitute for its required full arrays. Defaults in the wrapper refer to the original account's paths; use an explicit smoke path when needed:

```bash
bash code/run_metric_pilot.sh NEW_RUN_NAME /path/to/full/passing/smoke
```

The public wrapper skips the private-transfer package check when its optional manifest is absent. Recorded inference and analysis modules are unchanged from the run. The wrapper checks for existing GPU compute jobs and estimated storage headroom, then starts the fixed pilot and its checks. It uses a lock and stable run name for resume, refuses changed identities, saves failures and cannot fall back to CPU inference. It deletes no data and downloads no models.

At first launch, allow at least 8 GB estimated account headroom under the announced 30 GB quota. This is an estimate, not a direct quota query. The completed solver calls summed to about 8 hours 20 minutes, excluding output writing, validation and analysis. Runtime varies.

Status: `results/metric_pilot_launch/status.txt`. Metadata handoff: `results/metric_pilot_launch/metadata_handoff.tar.gz`. Large arrays stay separate from the metadata archive.
