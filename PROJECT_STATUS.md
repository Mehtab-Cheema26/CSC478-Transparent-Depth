# Proposal coverage and remaining work

**December 7 update:** the [corrected L515 pilot](results/transcg_metric_l515_v1/README.md) is complete and reviewed: 76 frames, 13 development scenes, five seeds, four conditions, 1,520 calls, plus corrected global/patchwise and standalone prior checks. The primary AnchorD comparison is inconclusive; global C to D improves. The older pending-correction statuses below describe the December 6 audit state and are superseded for this rerun. Full report/Word/PDF integration and the remaining proposal/submission items are still pending.

**December 6 correction:** [TransCG L515 decoding used the wrong divisor](TRANSCG_DEPTH_UNITS_AUDIT.md). Its historical artifacts reproduce numerically, but L515 centimetre claims and method comparisons need corrected evaluation. The TransCG depth core is therefore not physically validated in full. Earlier completion statuses below describe saved historical records. Segmentation and ClearGrasp are separate from this conversion error.

Reviewed December 6, 2026 against the supplied **CSC478_Project_Proposal (3) (2).pdf**, Sections 3–5, and the instructor feedback. Source PDF SHA-256: `95c82ebceee64f22ca601954bfa5ae4caba6435274a2ca829253d40a3ca89772`. The integrated [report draft](REPORT.md), [PDF](reports/Final_Report_Draft.pdf), [Word document](reports/Final_Report_Draft.docx) and [submission checklist](SUBMISSION_CHECKLIST.md) include the reviewed ClearGrasp depth results.

The implemented TransCG mask work is complete, and historical depth artifacts reproduce. Correct physical evaluation of L515 is incomplete until the unit error is corrected. The proposal also includes ClearGrasp and point-cloud illustrations; the original proposal controls those commitments unless the team documents an agreed scope change.

| Proposal item | Status | Evidence or remaining action |
|---|---|---|
| Camera-specific physical depth decoding | **Corrected L515 pilot complete, December 7** | D435 `/1000`; L515 `/4000`. [Corrected L515 global/prior/AnchorD results](results/transcg_metric_l515_v1/README.md) are reviewed. The full report and Word/PDF exports still need integration; old L515 physical-unit findings remain withdrawn |
| Single-frame RGB + sensor-depth input; no project-specific network training (§3) | Complete on TransCG | Frozen pretrained DINO/SAM/DA3 use; current and original depth runners |
| Text-guided DINO → SAM masks and a shared small dilation (§3.2) | Complete | Three prompts × two settings, 912 pilot masks; [mask report](MASK_RESULTS.md) |
| Reference-mask oracle before predicted-mask integration (§3.7) | Complete | Original oracle A–E; controlled oracle F/G; original data retained |
| DA3 Mono prior with metric alignment (§3.3–3.4) | Complete for evaluated methods | DA3 input-cache hashes, global C/C2/D, controlled F/G |
| Separate masking the fit from masking the output (§3.5, §5.3) | Complete | C → C2 → D comparisons with the same Huber loss |
| Mask-aware AnchorD primary comparison (§3.6, §5.3) | Complete on pilot | 152 frames × seeds 0–4 × four conditions; [controlled results](results/anchord_pilot_v1/analysis.md) |
| Mask quality: predicted versus reference, erosion/dilation (§5.3) | Complete with a limitation | Predicted/reference/radius-0/radius-3 controlled F/G; oracle edge perturbation A–E. Older eroded/dilated AnchorD results were uncontrolled and cannot support causal conclusions |
| Sensor-specific results and paired wins (§5.2–5.3) | Complete | Separate D435/L515 tables, scene/frame wins, seed means and scene intervals |
| TransCG official test split with permitted subsampling (§4.1, §5.1) | Complete for the declared subsets | Pilot depth: 152/13 scenes. Expanded **segmentation only**: 1,036/52 scenes, new 39 reported separately |
| ClearGrasp real test set, initially a subset if needed (§4.1, §5.1) | Complete for declared sample; reviewed December 6 | [286 masks](CLEARGRASP_MASK_RESULTS.md) and [depth analysis](results/cleargrasp_results/README.md): 113 test plus 173 validation frames, seven simple methods and five-seed F/G. Frame-independence assumptions and per-pixel control failures remain limitations |
| RMSE, MAE, REL and δ thresholds (§5.2) | Complete in saved depth records | Current supplementary summary reports all metrics; MAE remains the primary endpoint |
| Runtime and valid-depth coverage (§5.2) | Complete for the declared diagnostic sample | [Full-pipeline timings](DA3_AND_RUNTIME_RESULTS.md): four fixed frames, three repetitions per grounder; startup and warmup separate. Prior coverage is recorded. Not a representative runtime benchmark |
| Mask-area grouping (§5.3) | Complete as descriptive analysis | Original A–E study plus current controlled pilot supplementary table; no post-hoc change to primary endpoints |
| Independently assess the monocular prior (§4.4) | Complete for the declared diagnostic | [152-frame standalone assessment](DA3_AND_RUNTIME_RESULTS.md): no output fusion, sensor-aligned priors, rank and explicitly reference-fitted geometry diagnostics. All regenerated priors match original hashes; reference-fitted error is not deployable accuracy |
| Side-by-side depth maps and 3D point clouds (§5.4) | **Partial** | Historical oracle depth figure exists. Current controlled qualitative depth maps and calibrated point-cloud artifacts were not saved with the pilot; a short selected-frame export is needed |
| Final report (§4.3) | Integrated draft; final submission pending | TransCG, ClearGrasp segmentation/depth, standalone DA3 and runtime results are integrated. Final format and report deadline remain unconfirmed |
| Instructor-requested Depth Pro comparison | **Unperformed in reviewed evidence** | Feedback explicitly requests comparison. No code/results found on published branches; complete it or disclose the omission. No approved scope reduction is recorded |
| SprayD/independent background-depth test (§4.1, §5.2) | Optional; not completed | Proposal says “may” use SprayD. No independent background reference results found. Do not use TransCG sensor-derived background as independent truth |
| Additional mono models, separate patchwise method, full-dataset evaluation (§4.4) | Optional | Simplified patchwise E/E0 is implemented. Additional models and broad depth runs are not required to call the declared TransCG pilot complete |
| Boundary blending / patch-size ablation (§3.5, §5.3) | Optional; not established | The proposal describes these as possible extensions, not completed contributions |

## What can be concluded now

Predicted-mask AnchorD increases D435 error by 1.44 cm in the historical pilot. The earlier L515 benefit and secondary contrasts require re-evaluation after correcting units. Their old numerical reproduction does not establish physical accuracy. Matching keys do not force equal initialization after the valid-pixel pool changes.

The 39 additional scenes provide segmentation evidence only. ClearGrasp provides cross-dataset depth evaluation, not a generalization benefit from masking: G has higher mean error in every folder, with D435 test inconclusive. Predicted-mask errors are not the sole explanation because reference masks do not reverse the pattern. No robot-success, independent-background-preservation or completed point-cloud evaluation is established.

## Next work in order

Before the older tasks below, complete the corrected-unit TransCG protocol, smoke/control checks and L515 evaluation. Released intrinsics have been retrieved and attributed, but correct input units are also necessary for calibrated point clouds. Preserve the historical results and avoid treating division of old MAEs by four as a corrected experiment.

1. Export a few previously fixed pilot examples with the passed seed-control environment and retained depth arrays. Use the existing smoke list, a declared seed and both reference and predicted conditions. Supply actual camera intrinsics for point clouds; never guess calibration. This is a short qualitative run, not another 3,040-call experiment.
2. The teammate's ClearGrasp depth comparisons are reviewed and integrated. Retain the separate 113-test/173-validation reporting, exact numerical records, input/source identities and GPU-repeatability caveats during final editing.
3. Resolve the instructor-requested Depth Pro comparison. It remains unperformed in published evidence and must not disappear from the completion checklist.
4. Finalize the integrated report once the pending evidence arrives. The completed [prior diagnostics and pipeline timings](DA3_AND_RUNTIME_RESULTS.md) are already incorporated, including their reference-fitted and timing-sample caveats. Confirm the final-report requirements and leave unperformed items explicit.

Depth on the 39 new TransCG scenes remains on hold. An available GPU is not a substitute for the missing input/cache access, calibration or benchmark definition. [REPRODUCING.md](REPRODUCING.md) identifies what is needed from the lab.
