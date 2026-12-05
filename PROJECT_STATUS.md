# Proposal coverage and remaining work

Reviewed December 1, 2026 against the supplied **CSC478_Project_Proposal (3) (2).pdf**, Sections 3–5. Source PDF SHA-256: `95c82ebceee64f22ca601954bfa5ae4caba6435274a2ca829253d40a3ca89772`.

The implemented TransCG core is complete and has reproducible saved evidence. This is not a claim that every proposed deliverable is complete. The proposal explicitly includes ClearGrasp and point-cloud illustrations, while an older README described them collectively as optional. The original proposal controls this checklist unless the team documents an agreed scope change.

| Proposal item | Status | Evidence or remaining action |
|---|---|---|
| Single-frame RGB + sensor-depth input; no project-specific network training (§3) | Complete on TransCG | Frozen pretrained DINO/SAM/DA3 use; current and original depth runners |
| Text-guided DINO → SAM masks and a shared small dilation (§3.2) | Complete | Three prompts × two settings, 912 pilot masks; [mask report](MASK_RESULTS.md) |
| Reference-mask oracle before predicted-mask integration (§3.7) | Complete | Original oracle A–E; controlled oracle F/G; original data retained |
| DA3 Mono prior with metric alignment (§3.3–3.4) | Complete for evaluated methods | DA3 input-cache hashes, global C/C2/D, controlled F/G |
| Separate masking the fit from masking the output (§3.5, §5.3) | Complete | C → C2 → D comparisons with the same Huber loss |
| Mask-aware AnchorD primary comparison (§3.6, §5.3) | Complete on pilot | 152 frames × seeds 0–4 × four conditions; [controlled results](results/anchord_pilot_v1/analysis.md) |
| Mask quality: predicted versus reference, erosion/dilation (§5.3) | Complete with a limitation | Predicted/reference/radius-0/radius-3 controlled F/G; oracle edge perturbation A–E. Older eroded/dilated AnchorD results were uncontrolled and cannot support causal conclusions |
| Sensor-specific results and paired wins (§5.2–5.3) | Complete | Separate D435/L515 tables, scene/frame wins, seed means and scene intervals |
| TransCG official test split with permitted subsampling (§4.1, §5.1) | Complete for the declared subsets | Pilot depth: 152/13 scenes. Expanded **segmentation only**: 1,036/52 scenes, new 39 reported separately |
| ClearGrasp real test set, initially a subset if needed (§4.1, §5.1) | **Partial, updated December 5** | [286 frozen masks and segmentation scores](CLEARGRASP_MASK_RESULTS.md) completed and verified: 113 test frames plus 173 validation frames. Predicted-mask depth comparisons remain pending; the teammate owns D/G depth runs |
| RMSE, MAE, REL and δ thresholds (§5.2) | Complete in saved depth records | Current supplementary summary reports all metrics; MAE remains the primary endpoint |
| Runtime and valid-depth coverage (§5.2) | Complete for the declared diagnostic sample | [Full-pipeline timings](DA3_AND_RUNTIME_RESULTS.md): four fixed frames, three repetitions per grounder; startup and warmup separate. Prior coverage is recorded. Not a representative runtime benchmark |
| Mask-area grouping (§5.3) | Complete as descriptive analysis | Original A–E study plus current controlled pilot supplementary table; no post-hoc change to primary endpoints |
| Independently assess the monocular prior (§4.4) | Complete for the declared diagnostic | [152-frame standalone assessment](DA3_AND_RUNTIME_RESULTS.md): no output fusion, sensor-aligned priors, rank and explicitly reference-fitted geometry diagnostics. All regenerated priors match original hashes; reference-fitted error is not deployable accuracy |
| Side-by-side depth maps and 3D point clouds (§5.4) | **Partial** | Historical oracle depth figure exists. Current controlled qualitative depth maps and calibrated point-cloud artifacts were not saved with the pilot; a short selected-frame export is needed |
| Final report (§4.3) | Current core report complete; full-proposal submission pending | Current report, illustrated report and evidence links are consolidated. Remaining experiment gaps must be reported or explicitly scoped out |
| SprayD/independent background-depth test (§4.1, §5.2) | Optional; not completed | Proposal says “may” use SprayD. No independent background reference results found. Do not use TransCG sensor-derived background as independent truth |
| Additional mono models, separate patchwise method, full-dataset evaluation (§4.4) | Optional | Simplified patchwise E/E0 is implemented. Additional models and broad depth runs are not required to call the declared TransCG pilot complete |
| Boundary blending / patch-size ablation (§3.5, §5.3) | Optional; not established | The proposal describes these as possible extensions, not completed contributions |

## What can be concluded now

Predicted-mask AnchorD increases D435 error by 1.44 cm and lowers L515 error by 1.55 cm in the controlled pilot. The L515 oracle-mask contrast and predicted-versus-oracle contrast both include zero. Thus the observed predicted-mask benefit does not establish an advantage over reference masks or isolate removal of corrupted glass constraints as the mechanism. Matching keys preserve repeatability while a changed valid-pixel pool can still change initialization.

The 39 additional scenes provide segmentation evidence only. No claim of cross-dataset depth generalization, improved robotic grasp success, independent background preservation or completed point-cloud evaluation is supported yet.

## Next work in order

1. Export a few previously fixed pilot examples with the passed seed-control environment and retained depth arrays. Use the existing smoke list, a declared seed and both reference and predicted conditions. Supply actual camera intrinsics for point clouds; never guess calibration. This is a short qualitative run, not another 3,040-call experiment.
2. Review the teammate's ClearGrasp predicted-mask D/G depth comparisons using the fixed 286-frame manifest and published masks. Keep the 113 test and 173 validation frames separate, and preserve the declared protocol and original TransCG manifest.
3. Integrate the completed [standalone prior diagnostics and pipeline timings](DA3_AND_RUNTIME_RESULTS.md) into the group report, including their development-frame scope, reference-fitted diagnostic caveat and small timing sample.
4. Add those results to the current report, or explicitly document a reduced submission scope with the team/instructor. Leave unperformed items marked incomplete.

Depth on the 39 new TransCG scenes remains on hold. An available GPU is not a substitute for the missing input/cache access, calibration or benchmark definition. [REPRODUCING.md](REPRODUCING.md) identifies what is needed from the lab.
