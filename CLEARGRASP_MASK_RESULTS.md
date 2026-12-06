# ClearGrasp mask results

Completed December 5, 2026 on an NVIDIA GeForce RTX 4080, dh2020pc07. All 286 masks, per-frame scores, configuration and provenance files are included on `cleargrasp`.

This evaluates our predicted segmentation masks on the ClearGrasp dataset. It does not run the ClearGrasp depth-completion network and does not establish a depth improvement from masking.

## Frozen setup

The unchanged `cleargrasp_manifest.json` fixes 286 real images: 90 real-test/d415, 23 real-test/d435 and 173 real-val/d435. No ClearGrasp scores were used to choose settings. Reused the TransCG predictor and settings: prompt `glass`, box threshold 0.30, text threshold 0.25, radius-3 dilation with a 7 by 7 elliptical kernel, Grounding DINO Tiny and SAM 2.1 Hiera Small. Model revisions match the frozen TransCG revisions; torch is 2.8.0+cu126 and transformers 4.57.1. No additional model training or retuning was performed.

Each prediction is a full-image-size, single-channel PNG with 0 for background and 255 for the selected region. Empty predictions remain all-black files. Full keys distinguish repeated image numbers across folders.

## Results

Each value is the mean of per-frame scores against ClearGrasp's released object masks. Empty outputs are included. The all-images aggregate mixes test and validation and is descriptive; the real-test-only row is computed from the unrounded per-frame CSV.

| Split | Camera | Frames | IoU | Precision | Recall | Empty |
|---|---|---:|---:|---:|---:|---:|
| real-test | d415 | 90 | 74.63% | 79.92% | 87.87% | 3 |
| real-test | d435 | 23 | 36.50% | 45.18% | 48.21% | 8 |
| real-test combined | both | 113 | 66.87% | 72.85% | 79.80% | 11 |
| real-val | d435 | 173 | 73.43% | 79.05% | 85.87% | 4 |
| all images, descriptive | both | 286 | 70.84% | 76.60% | 83.47% | 15 |

The overall empty fraction is 15/286 = 5.24%; test-only is 11/113 = 9.73%. The real-test/d435 subgroup has 8/23 = 34.78% empty outputs, compared with 3/90 = 3.33% for real-test/d415 and 4/173 = 2.31% for real-val/d435.

## Interpretation and limits

The mask settings selected on TransCG transfer to these ClearGrasp images without retuning. Mean overlap is higher than the TransCG development result (43.43%) and additional-scene result (34.58%), but this is a comparison of different image sets, resolutions and reference conventions, not a paired algorithmic improvement. Do not report all 286 as test frames.

Performance is uneven. The 23-frame real-test/d435 group is much weaker than the other two groups. Since the scene/image composition also differs, these summaries do not isolate a causal camera effect. In particular, real-val/d435 performs substantially better than real-test/d435 despite using the same camera label.

The 15 empty outputs have not been traced to a particular pipeline stage. The earlier TransCG diagnosis does not establish their cause. Nonempty outputs can also be wrong; at least one nonempty prediction has zero IoU. Segmentation overlap does not guarantee useful sensor exclusion or better depth. The subsequent [ClearGrasp depth comparisons](results/cleargrasp_results/README.md), reviewed December 6, show no mean AnchorD benefit from masking in the three folders.

## Files and verification

- [Masks and receipts](masks/cleargrasp_glass_dilate3/): all 286 PNGs, config, model versions and per-mask hashes/input identities.
- [Per-frame scores](results/predicted_masks/cleargrasp_glass_dilate3/per_frame.csv), [group means](results/predicted_masks/cleargrasp_glass_dilate3/summary.csv), [lab report](results/predicted_masks/cleargrasp_glass_dilate3/MASK_QUALITY.md) and [run identity](results/predicted_masks/cleargrasp_glass_dilate3/identity.json).
- [Local review receipt](results/predicted_masks/cleargrasp_glass_dilate3/review.json), including the unrounded test-only aggregate and archive hash.
- [Run and handoff instructions](CLEARGRASP_MASKS.md).

The lab verified all selected RGB/depth/reference/mask files against the frozen manifest before scoring. After transfer, local review checked all PNG names, dimensions, encoding, hashes and areas; original input/code identities; actual model revisions/software versions; metric arithmetic; and all summary means. Two selected masks were also viewed. This review did not rerun the neural models or independently rescore against locally downloaded reference masks.

The transferred archive SHA-256 is `c88a82b079e280befa34275176e660ab6f7b969bd8a78fe4876f76c2cf877645`.

The subsequent [full-pipeline timing and standalone DA3 assessment](DA3_AND_RUNTIME_RESULTS.md) are complete in a separate depth environment. All 152 regenerated priors match their historical hashes. ClearGrasp depth results are now [published and reviewed](results/cleargrasp_results/README.md), with separate test/validation reporting and numerical-repeatability caveats. Existing TransCG masks, priors and results remain unchanged.
