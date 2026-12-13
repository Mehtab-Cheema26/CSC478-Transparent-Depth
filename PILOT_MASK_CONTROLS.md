# Pilot mask preservation and AnchorD controls

Current physical-depth conclusions use the [corrected L515 results](results/transcg_metric_l515_v1/README.md) and [current report](REPORT.md). Historical depth comparisons below document the original control setup; the old L515 centimetre values are superseded.

Mask generation and evaluation are complete. The 152-frame pilot masks and the 1,036-frame expansion remain fixed. These controls identify existing empty predictions for controlled AnchorD checks. They do not regenerate masks, change settings or launch depth inference.

## Current depth review status

The team received `predicted_results.zip` containing complete 152-frame predicted-mask depth runs for `gdino_sam2_glass` and `gdino_sam2_glass_dilate3`. Each run contains 1,216 rows for A, B, C, C2, D, E0, E and G, at full resolution with `skip_f=true`. The comparison tables reuse F from the older oracle run. The received mask scores and areas match the committed predictions; A, B and C match the earlier baseline.

On L515, the primary dilated-mask D run has mean absolute error 15.34 cm compared with 20.66 cm for C. D has lower scene-average error in all 13 pilot scenes. On D435, D is worse than C: 1.67 cm versus 1.04 cm. These A–E comparisons are unaffected by the reported AnchorD initialization issue.

The [controlled five-seed pilot](results/anchord_pilot_v1/analysis.md) is complete and supersedes matching single-run F/G conditions. The original uncontrolled observations, including older mask-edge runs, cannot support causal masking conclusions. Current controlled D-versus-F comparisons use a fresh controlled F, and the old D files were reproduced against the pilot's inputs before use. [Current interpretation](REPORT.md).

The source ZIP SHA-256 is `ad13bfee0f0d71b459a010aa6fa5bd785a5b645c748aae45978f607bb29e4373`. The received files are published under [results/lab_predicted/](results/lab_predicted/), with originals preserved separately and D provenance in [the controlled pilot](results/anchord_pilot_v1/d_provenance.json).

## Control artifacts

| File | Purpose |
|---|---|
| [Empty frames](controls/pilot_masks/empty_frames.json) | All 14 pilot frame keys with empty predictions at both dilation settings |
| [Empty case details](controls/pilot_masks/empty_cases.csv) | Camera, original manifest position, mask paths and hashes, dataset-relative paths and previous F/G errors |
| [Four smoke frames](controls/pilot_masks/smoke_frames.json) | One empty case per camera plus the original paired nonempty pilot example |
| [Preservation inventory](controls/pilot_masks/mask_preservation.json) | Fingerprints of all 1,948 saved mask PNGs, their metadata and the frozen manifests/protocol |
| [Control receipt](controls/pilot_masks/receipt.json) | Settings, source archive identity, counts and fingerprints of the control artifacts |
| [CPU verifier](code/18_verify_masks.py) | Checks preserved files and control-case classification without loading models |

The inventory covers 912 pilot masks across six conditions and 1,036 expansion masks. JSON fingerprints use canonical JSON to tolerate Git's platform line-ending conversion. PNG fingerprints use the exact file bytes. The verifier checks coverage within those seven protected mask folders; unrelated experiment folders can coexist. The existing expansion protocol continues to verify the original pilot results and masks.

The working primary masks remain `masks/gdino_sam2_glass_dilate3/`. `masks/gdino_sam2_glass/` is the undilated secondary set. The prompt is glass, dilation radius 3, box threshold 0.30 and text threshold 0.25, using the recorded original model revisions. Do not replace `manifest.json` or retune settings using the 39 new scenes.

## Verify the mask artifacts

After activating the existing compatible environment, run from this branch's project root:

```bash
python code/18_verify_masks.py
```

This is a CPU file check. It requires the already used OpenCV and NumPy packages but does not load DINO, SAM, DA3 or AnchorD, download data or use the GPU. It stops on changed fingerprints, wrong frame coverage, missing files or a control mask that is not empty as recorded.

The case JSON files are inputs for the planned control harness. The existing `05_run_all_da3.py` reads the original `manifest.json` and does not accept an alternate frame-list argument. Preserve that original manifest while adding subset selection to the control workflow.

Dataset paths in the CSV are relative to the directory containing `sceneN/` folders. Resolve them against the existing pilot dataset directory or `data_expansion_52/transcg/` on the lab machine. Raw dataset files are outside Git; no extra download is required on the machine with the verified subsets.

## Empty mask observations

All 14 cases have zero predicted foreground and a positive reference foreground area. They comprise four D435 and ten L515 frames. Both mask variants are empty for every listed case. A later [fixed-setting diagnostic rerun](MASK_DIAGNOSTICS.md) found no retained DINO boxes in all 14, with strongest query scores below 0.30; SAM was never called. All final masks reproduced exactly. Historical intermediates were not saved, and this pilot diagnosis does not establish the path for every expanded-set empty or fix the separate AnchorD initialization issue.

The received results reproduce an absolute F/G MAE gap of up to 3.8941 cm on L515 empty-mask cases. Matching inputs and controlled initialization should remove a mask-induced difference when the mask itself changes no sensor pixels. The raw depth arrays, initial states and installed AnchorD revision were not included in the ZIP, so the rerun should explicitly compare its arrays and record that metadata.

The two mask runs' G errors on these empty cases differ by at most 0.0035 cm, approximately 0.035 mm. That small variation is distinct from the large F/G discrepancy and does not by itself establish a substantial cross-condition randomization effect. In all 14 empty cases the simpler methods satisfy C = C2 = D and E0 = E to numerical precision.

The two selected empty smoke cases are chosen to reproduce the largest observed discrepancy for each camera. They are diagnostic examples, not an unbiased performance sample. The nonempty smoke cases are scene 41, viewpoint 216, from both cameras.

## Control checks implemented and passed

The checklist below records the implemented design. Passing full-resolution GPU checks and completed repeated-seed results are in [ANCHORD_CONTROLS.md](ANCHORD_CONTROLS.md). It is methodological context, not an unfinished task list.

The implemented control checks were:

1. Record the installed AnchorD revision, software versions, solver settings, mask/manifest fingerprints and DA3 cache identity. Reuse the existing cached DA3 predictions and fixed scoring region.
2. Assign explicit random keys from frame identity, camera and repeat seed. Reset the solver's actual internal random state for each method call. Seeding NumPy once does not control a separate JAX random generator.
3. Compare F and G on the empty cases with identical input arrays and matched keys. Check complete predicted-depth arrays and metrics within a declared numerical tolerance, rather than relying on rounded MAE alone.
4. Repeat the checks with method order reversed, frame order changed and a simulated stop/resume. A frame's result should not depend on unrelated earlier calls.
5. Use the nonempty cases to check repeatability and order/resume behavior while exercising a real mask change. F and G are not expected to agree when their sensor inputs differ.
6. Check timing, then agree and freeze the repeated-seed list and complete 152-frame comparison conditions. Compute a fresh controlled F baseline for each frame/seed instead of borrowing the old untagged F run.

Matching random keys on different valid-pixel pools can produce different starting estimates. An exact shared-initialization ablation is a separate design choice. Do not make the ordinary F baseline depend on the predicted mask without explicitly documenting it as a modified baseline.

Report paired frame/seed differences, variation across seeds and uncertainty over scenes. Repeating one frame across seeds does not create additional independent scenes. Controlled oracle-mask G runs are needed when revisiting the old oracle AnchorD claims; the predicted radius-3 condition remains primary and radius 0 remains secondary.

Depth evaluation on the 39 new scenes stays on hold pending a new agreed scope and protocol; the pilot controls and repeated-seed run are complete. Mask evaluation on those scenes and pilot empty-mask diagnosis are complete and frozen. Remaining original-proposal commitments are tracked in [PROJECT_STATUS.md](PROJECT_STATUS.md).
