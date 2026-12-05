# Final supplementary checks, version 1

Recorded December 5, 2026, before collecting the measurements below. Existing TransCG results and the 39-scene depth hold remain unchanged.

## Full-pipeline timing

Use the four previously fixed TransCG smoke frames: 98/0/D435, 94/90/L515, 41/216/D435 and 41/216/L515. They include known empty and nonempty mask outputs and both cameras. These are deliberately selected diagnostic examples, not a representative runtime sample.

Keep the frozen glass/radius-3 mask settings and the recorded DINO/SAM revisions. Run DA3 Mono at the original full-image process resolution, with no depth-cache shortcut. Measure RGB/sensor reading, segmentation including dilation, DA3 inference and resizing, and grounding separately. Grounding variants are global method D and AnchorD G with seed 0 and the recorded deterministic XLA flags. Use one warmup frame, then three repetitions of all four frames with the same inputs. Synchronize CUDA before and after timed GPU work and materialize AnchorD's output before stopping its timer.

Report startup/model load and warmup separately from steady-state frame times. Each variant's full-frame runtime is input reading plus segmentation plus DA3 plus that variant's grounding, not the sum of both alternative grounders. A process-level startup-inclusive total also includes checks and report writing and must be labelled accordingly. Record actual versions, GPU model, model revisions, source hashes and input hashes. Recomputed masks are compared with the preserved masks; differences are disclosed and never written over originals. Timing is not a new accuracy benchmark or proof of deterministic depth equality on a different driver.

## Standalone DA3 prior

Use the 152 frozen pilot frames, original full-resolution DA3 cache and its recorded hashes. This check is CPU-only and must not create or overwrite priors. Reference depth and sensor PNG hashes must match the controlled pilot. Score released reference glass pixels with valid reference depth; reference depth outside the objects is not treated as independent scene-wide truth.

Report the DA3 prior after global sensor alignment using (1) all valid sensor measurements, and (2) valid sensor measurements outside the reference glass mask. Neither output copies sensor readings into the depth map. The second is an explicitly oracle-assisted diagnostic, not a deployable baseline. Include scored-pixel coverage because invalid predictions must not disappear from the interpretation.

Also report two relative-geometry diagnostics on the reference glass region: Spearman correlation of DA3 values and reference depth, and a per-frame least-squares affine alignment fitted to those reference depths. The latter uses evaluation reference depth in the fit, so it is an optimistic diagnostic only, not deployable metric depth or an independent test. Report its scale, offset and error against a constant mean-reference-depth diagnostic. Negative fitted scales, constant DA3 predictions and nearly constant reference depth are flagged; undefined correlations remain missing with counts disclosed. These checks distinguish calibration limitations from some shape limitations without claiming to isolate the complete physical error mechanism.

All results are descriptive on development scenes. Do not choose new mask settings, tune DA3 or launch depth inference on the 39 additional scenes based on them.
