# Submission finalization

Reviewed December 6, 2026. Code is due December 10 according to the team. The final-report format, deadline and page cap have not been supplied; the earlier rubric was for the proposal. Main remains unchanged.

## Completed and integrated

- [x] Six TransCG mask conditions, 152 frames each.
- [x] Frozen 1,036-frame expansion, with the 780 frames from 39 additional scenes separate.
- [x] All 14 pilot empties traced; two nonempty controls; original masks reproduced.
- [x] Global C/C2/D and five-seed AnchorD comparisons, 3,040 calls.
- [x] All 286 ClearGrasp masks; 113 test and 173 validation frames reported separately.
- [x] ClearGrasp depth: 4,290 five-seed AnchorD calls and 4,004 simple-method rows reviewed; all five numerical analysis CSVs reproduced. GPU pixel-tolerance failures and frame-bootstrap limits remain disclosed.
- [x] Standalone DA3 assessment; all 152 priors match historical hashes.
- [x] Fresh full-pipeline timing on four fixed frames, startup and warmup separate.
- [x] Integrated report draft, with editable Word and PDF exports.

## Needed to finalize the proposed scope

| Item | Owner / input | Completion criterion |
|---|---|---|
| Controlled depth and 3D examples | Shared, lab export | Save selected-frame output arrays and identities; recompute metrics; use genuine intrinsics for side-by-side maps and calibrated point clouds |
| Requested Depth Pro comparison | Team | Complete a fair comparison or explicitly describe it as unperformed. Instructor approval of a scope reduction is not recorded |
| Final report requirements | Course instructions / team | Confirm deadline, format, page limit and supplementary-material rules |
| Final scientific review | Both authors | Add received results, verify numbers, units, captions and citations, and remove draft status only when accurate |
| Final code handoff | Both authors | Run relevant checks, verify reproduction instructions and agree the branch/commit to submit. Preserve original data and records |

ClearGrasp depth results are available and reviewed; there is no longer a results dependency on that run. Depth on the 39 new TransCG scenes remains on hold. Full-dataset depth, SprayD, blending and grasp-success evaluation are not necessary for the declared core; do not claim they ran.

## Keep these qualifications

- The depth pilot also selected settings and is development evidence.
- The additional 39 scenes evaluate segmentation only.
- Predicted-mask AnchorD helps L515 and harms D435 in the pilot. The reference-mask L515 interval crosses zero; the mechanism is unresolved.
- Reference-fitted prior errors use scoring truth and are optimistic diagnostics.
- Four timing frames do not establish representative throughput.
- Using ClearGrasp data is distinct from executing its network.
- Old uncontrolled F/G values and figures are historical.
- ClearGrasp D is worse than F on D435 test; intervals spanning zero in the other folders do not prove equivalence. Reference-mask G showing the same pattern suggests imperfect masks are not the sole explanation, not that every mask effect is ruled out.
- ClearGrasp area/IoU groups are descriptive and confounded by folder/content; its intervals assume independent frames. Its GPU pixel controls did not fully pass.

## Draft verification

The combined saved-artifact verifier passed again on December 6: 1,948 preserved TransCG mask artifacts, 3,040 TransCG controlled depth calls, 140 empty-mask pairs, expansion bootstrap summaries, the mask/prior/timing supplement, and all ClearGrasp depth calls, scoring support and regenerated numerical summaries. The 15 ClearGrasp mask tests, 9 supplementary numerical tests and 9 new depth-analysis validation tests passed. These are offline integrity and analysis checks, not fresh GPU inference; archived GPU pixel controls still record failures.

The updated PDF draft has nine pages, two embedded figures and 25 clickable evidence/reference links. Source-relative links resolve; the exported Word document contains 13 editable tables. PDF page bounds were checked and the rendered layout reviewed. Word was checked structurally, without a separate Word application rendering. This review does not resolve the pending experimental scope or final course-format requirements.
