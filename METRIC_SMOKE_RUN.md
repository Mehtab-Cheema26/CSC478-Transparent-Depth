# Prepared corrected-unit smoke run

Prepared after the four-frame input preflight passed on dh2020pc07. On December 6 the user approved publication of this prepared branch and starting its 72-call lab validation. GPU results remain pending. Publication of subsequent issue findings or result changes still requires explicit approval.

## Scope

The [correction protocol](controls/transcg_metric_v1/PROTOCOL.md) fixes the four existing smoke frames, source/model settings, priors, masks and physical tolerances. `39_run_transcg_metric_smoke.py` explicitly uses the new metric loader, recording its source, camera divisors and actual corrected-array fingerprints in the run identity. It never replaces the historical shared loader. It imports and initializes PyTorch before JAX, matching the account's successful CUDA test.

`40_check_metric_smoke.py` launches three independently identified passes:

1. Four frames, seeds 0 and 1, F/Gpred/Gref: 24 calls.
2. The same 24 units in a fresh process with frame, seed and method order reversed.
3. A stopped/resumed pass: seven units, an intentionally truncated final ledger line, then seventeen remaining units.

Total: **72 AnchorD calls**. It saves complete predicted arrays, corrected sensor/reference arrays, RGB, both masks, the unchanged relative prior and genuine per-camera intrinsics. These include the seed-0 illustration inputs. The long corrected pilot, global/standalone reruns and final plots are separate pending work.

Checks include exact unit coverage, identical corrected run identities, recorded key rules, empty-mask equivalence, pointwise/MAE tolerances, replay order and resume behavior. Every saved prediction's metrics are recalculated from its pixels. Original tolerances remain 1 mm per pixel, 0.01 cm glass MAE and 1e-6 initialization difference. Failures are recorded, not silently relaxed. A failed control run also gets a package containing the available evidence for review.

## Lab execution once the code is available there

Use a dedicated checkout with the existing depth environment and data/cache paths. The prepared launcher is:

```bash
bash code/run_metric_smoke.sh
```

Run it inside tmux. Progress is written to `results/metric_smoke_launch/status.txt`, with a timestamped log. Output arrays and ledgers stay under `results/transcg_metric_v1/<new_run_name>/`. The handoff archive is stored alongside the launch logs, with its SHA-256 printed. No new model weights, masks, images or priors are downloaded.

Review the package and control report before planning the corrected L515 pilot. The launcher does not start a full pilot or publish results. Keep the checkout unchanged while it runs.

## Local verification

```bash
python -m unittest discover -s code -p test_metric_smoke.py -v
python -m unittest discover -s code -p test_transcg_metric.py -v
```

The tests use synthetic arrays and input fixtures. They exercise unit decoding, source/hash rejection, selection/output boundaries, saved-array integrity, metric recomputation and independent pixel/MAE failure modes. A passing local test suite does not establish GPU numerical repeatability; that is what the lab smoke run measures.

Local result: **25 tests passed** (18 smoke/control tests and seven unit/geometry tests). Both command-line help interfaces and Python source syntax were checked. The original inference runner, shared loader, manifests, masks and historical result files were not edited. The live GPU smoke results remain pending.
