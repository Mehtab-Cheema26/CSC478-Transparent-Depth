# Supplementary diagnostic with a fresh DA3 cache

Recorded December 5, 2026, before generating or scoring these predictions. The previous original-cache protocol remains unchanged and usable if that cache is recovered.

## Reason for this separate run

The user's lab home contains the verified TransCG images and the segmentation venv, but a recursive search found no DA3 cache or depth environment. Access to another account is not needed for a new standalone diagnostic. Create a separately named cache rather than delay all work or mislabel new predictions as the historical cache. No prediction scores prompted this amendment.

## Fixed inputs and models

Use all 152 original manifest frames, with unchanged sensor/reference/mask hashes from the controlled pilot. Record RGB hashes too. Existing data root: $HOME/CSC478-Expansion/data_expansion_52/transcg. No new TransCG download, resampling, 39-scene depth evaluation or mask-setting selection.

Use DA3 Mono Large, checkpoint depth-anything/DA3MONO-LARGE at f465978e618db8cc79c83b8bbf24964857db1875 and DA3 source 10c00f31ea73211019a3095226d60627922bb9d9. Record actual checkpoint/config hashes and software/device identity before prediction. Inference follows the original call: RGB input, process_res=image width, nearest resize to the input image dimensions and float32 output. No training or calibration against reference depth occurs while generating predictions.

Write only cache/da3_standalone_fresh_v1/DA3MONO-LARGE/<scene>_<idx>_<cam>_s1.0.npy, with immutable run identity and per-file receipts. Do not overwrite existing caches. Resume only with the same identity and verified existing files. Compare each generated file's SHA-256 with the original recorded cache hash and disclose the match count; a different hash does not by itself quantify an accuracy difference.

## Analysis and interpretation

Use exactly the standalone analyses declared in final_checks_v1: sensor-all and oracle-excluded global alignment without sensor-output fusion, coverage, and reference-fitted affine/rank diagnostics. Reference-fitted errors remain optimistic diagnostics, not deployable test accuracy. Save to results/standalone_da3_fresh_v1 and label as a new diagnostic run. Do not pool it with old F/G results or attribute old method differences using unmatched priors.

## Timing

Keep the original four-frame, three-repetition timing design. Resolve DA3 from the same pinned local snapshot and record its hashes. Prepare weights separately, then measure fresh inference without network downloads. This is timing in the new recorded environment; it does not certify historical F/G numerical equivalence.
