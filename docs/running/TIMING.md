# Corrected timing reproduction

Saved-record check, with the project NumPy/OpenCV dependencies installed:

```bash
python code/47_verify_corrected_timing.py
```

This reads the corrected timing source/metadata and verifies a temporary copy.
It does not overwrite archived records or load neural models.

For new inference, coordinate the GPU, use the existing lab environment and
verified TransCG data/DA3 checkpoint, then copy the preserved package identity:

For an exact replay of the recorded source version, use an isolated checkout
of commit `ec6479a` before the mask-verifier filename cleanup. The current
branch keeps the original diagnostic source for receipt verification but
uses the renamed mask-checking command for current diagnostics. Never change
an archived identity to make a different source version pass its gate.

```bash
cp controls/metric_timing_v1/package_identity.json METRIC_TIMING_PACKAGE.json
python code/45_verify_metric_timing.py --check-package
```

The frozen runner's available arguments are documented by
`python code/44_time_metric_pipeline.py --help`. Use a new run name, the correct
data root and existing local checkpoint. Do not run an old launcher against
different paths without reviewing them. The exact measured sources remain
unchanged so their recorded fingerprints continue to verify.

The original four frames include two empty detections. These times are a
diagnostic comparison, not general throughput. Historical December 5 timings
remain preserved separately and are superseded for current report numbers.
