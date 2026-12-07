# Corrected-unit L515 pilot

Prepared December 6, 2026, after the fixed four-frame corrected-unit validation and before collecting this pilot. This is a correction of the L515 input units. It does not select settings from corrected pilot scores.

## Fixed selection and comparisons

Use exactly the 76 L515 frames from the original 152-frame manifest (13 development scenes). Keep full 1280 by 720 resolution, the frozen DA3 Mono cache, released reference masks and both existing glass predicted-mask sets unchanged. Decode both released L515 sensor and reference PNGs by 4000 into metres. Do not divide final historical scores by four. No new scenes, model downloads, mask generation or prompt tuning.

Run seeds 0, 1, 2, 3 and 4 for each frame, with F, G using predicted radius-3 masks, G using predicted radius-0 masks and G using reference masks. Total: 1,520 calls. Predicted radius-3 G minus F remains primary. The other G comparisons and global D controls are secondary. Preserve the original AnchorD source, solver parameters and physical thresholds, and the shared per-frame/per-seed random key. Each call explicitly resets that key. All methods are scored against the released reference glass region, including its fixtures.

This run reports L515 only. It neither repeats nor pools historical D435 outputs and does not certify their full provenance. The 39 new-scene depth evaluation remains on hold.

## Validation and persistence

Require the successful, matching 72-call corrected smoke run. Verify its exact coverage, saved input/output hashes, recomputed metrics, empty-mask equivalence, reverse order and stopped/resumed comparisons before inference. Require the same source files shared with that smoke, software, GPU, driver, solver, divisors and key rule. The fourth condition changes only which already-frozen predicted mask is read. Check empty-mask comparisons for both predicted mask variants in the completed pilot, using the existing pixel 1 mm, MAE 0.01 cm and initialization 1e-6 tolerances. Do not relax a tolerance based on results.

Save complete corrected input bundles and full prediction arrays in a new namespace. Record raw file/prior/mask fingerprints, actual solver inputs, initialization, source/software/device identities and per-call timing. Resume only with identical identities and verified saved arrays and metrics. An exclusive process lock prevents concurrent writes; a stopped run can be resumed using its original name. Save and report failures rather than skipping frames or replacing them. GPU inference cannot fall back to CPU. Initialize PyTorch CUDA before importing JAX, retain x64, no preallocation and the deterministic XLA flags from the passing smoke.

The launcher requires at least 8 GB of account headroom under the announced 30 GB quota, and 8 GB filesystem free space, before the first start. This estimate is a guard, not a quota measurement or guarantee. It writes a small metadata/analysis handoff without duplicating the large depth arrays. Arrays remain on the lab for review or a separate transfer. No data deletion is automatic.

## Deterministic comparisons and analysis

Regenerate A, B, C, C2, D, E0 and E for the three frozen mask choices using the existing global/patchwise algorithms, unchanged depth-space fit parameters and corrected inputs. Regenerate standalone sensor-all and reference-mask-excluded affine priors, plus explicitly labelled reference-fitted geometry diagnostics. These are new CPU computations, not corrected copies of legacy CSV values. Record their source and environment identities.

Require exact pilot frame/seed/condition coverage and verify every saved prediction against its recorded metrics and input fingerprints before analysis. Average seeds within frames, then use 10,000 whole-scene bootstrap replicates, seed 0, for paired differences. Seeds are repeated measurements, not extra scenes. Report seed-specific means, coverage and scored support. Partial coverage is disclosed and comparisons with differing support are not described as a matched-pixel accuracy test. Reference-fitted prior results use scoring truth and are diagnostics, not deployable accuracy. These remain development-scene comparisons, not a new held-out depth test.

Publication of new issue findings, results and code requires the user's explicit approval. Preparing this protocol and tools does not publish them or start inference.
