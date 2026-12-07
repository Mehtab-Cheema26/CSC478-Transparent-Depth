# Corrected-unit TransCG evaluation

Prepared December 6, 2026 after the [unit audit](../../TRANSCG_DEPTH_UNITS_AUDIT.md), before collecting corrected inference results. This is a correction of physical input semantics, not tuning based on a new score. Historical results and protocols remain unchanged.

## Inputs and conversion

Keep the original 152-frame manifest, frozen mask settings/PNGs and verified DA3 prior cache. Decode released uint16 depth as D435 `/1000` and L515 `/4000`, for sensor and reference depth. Preserve missing zero values. Do not generate new DA3 predictions, modify reference masks, add scenes or select a new prompt.

The separately tested `code/transcg_metric.py` defines conversion and backprojection. Any corrected runner must record its own source and this module, the unit convention, raw input hashes, prior/mask hashes, software, device, solver and key rule. Merely changing or monkey-patching the historical loader without recording the intervention is not a corrected run identity.

## Fixed diagnostic stage

Use the existing four smoke frames: 98/0/D435 and 94/90/L515 (empty predicted masks), plus 41/216 for both cameras (nonempty masks). Use seed 0 for declared illustrations, F, predicted radius-3 G and reference-mask G. Save full arrays, raw/corrected input identities and recomputed metrics. Generate global C/C2/D and standalone sensor-aligned diagnostics with the same declared fitting settings and correctly decoded inputs, in new output folders.

Before long repeated-seed runs, check the corrected input arrays, all four frames with seeds 0 and 1, empty-mask sensor equivalence, shared/declared keys, reverse order and resume behavior. Retain the prior pixel tolerance of 1 mm and MAE tolerance of 0.01 cm; do not silently relax them. Record failures and their numerical scope. Existing source/driver differences are not certified by old passing controls.

This account's successful GPU preflight imports/initializes PyTorch before JAX. Preserve pinned packages, source revisions, JAX x64, `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"`. Record the import-order requirement in the new launcher identity.

## Corrected comparison and reporting

The primary target remains predicted radius-3 G minus F, with reference-mask G and predicted radius-0 G as declared secondary controls, on the fixed pilot and seeds 0 to 4. Keep the original solver weights and intended physical validity/Huber thresholds; now apply them to actual metres. Coordinate the rerun scope with the depth teammate. At minimum the 76 L515 frames require corrected evaluation; retaining old D435 results requires verifying its preprocessing is identical and documenting the mixed run provenance. No long corrected run has started under this protocol.

Use seed-averaged frames and whole-scene intervals as before. Do not replace corrected optimization with division of old final MAEs by four. Label illustrative smoke results separately from the repeated-seed sample; do not select only favourable views after seeing corrected outputs. Qualitative clouds use released per-camera intrinsics and actual metre-valued depth, with shared visualization settings and explicit coordinate conventions.

Current status: calibration retrieval and seven offline unit/geometry tests complete; lab input preflight, corrected GPU controls, exported arrays, quantitative reruns and updated conclusions remain pending.
