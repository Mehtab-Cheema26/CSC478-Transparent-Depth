# Corrected full-pipeline timing

Twenty-four measured calls on four fixed TransCG frames, three repetitions per
grounder, plus two separate warmups. D435 /1000 and L515 /4000 decode into metres.
Every measured call generates fresh masks and DA3 priors. No model training.

| Grounder | Mean frame time (s) | Range (s) | Startup (s) | Warmup (s) |
|---|---:|---:|---:|---:|
| Global D | 0.365 | 0.323--0.399 | 18.946 | 0.861 |
| AnchorD G | 17.660 | 10.205--21.524 | 17.664 | 68.889 |

Two selected frames have empty detections and skip SAM. This is a diagnostic
sample, not representative throughput or a real-time performance claim.
Startup/warmup are separate; scoring, reference loading and writes are excluded
from frame timing. CUDA operations are synchronized; JAX outputs materialize
before their corresponding timers stop.

Run `python code/47_verify_corrected_timing.py` for offline verification of
recorded source/input identities, all rows and summary arithmetic. It works on
a temporary copy and preserves the archived receipts. It is not a new GPU run
or an independent rescore of prediction arrays.

The mask-checking command was subsequently renamed. The diagnostic source
version recorded by this experiment is preserved in `source_snapshot/`.
The verifier checks its recorded hash and uses it for source-identity review;
it does not execute the historical diagnostic script or rewrite run identities.

For a new coordinated lab run, follow [the timing guide](../../docs/running/TIMING.md). The exact frozen
sources and original transfer identity are preserved. Wording about private
transfer in the original identity describes collection time.
