# Submission finalization

Reviewed December 5, 2026. Code is due December 10 according to the team. The final-report format, deadline and page cap have not been supplied; the earlier rubric was for the proposal. Main remains unchanged.

## Completed and integrated

- [x] Six TransCG mask conditions, 152 frames each.
- [x] Frozen 1,036-frame expansion, with the 780 frames from 39 additional scenes separate.
- [x] All 14 pilot empties traced; two nonempty controls; original masks reproduced.
- [x] Global C/C2/D and five-seed AnchorD comparisons, 3,040 calls.
- [x] All 286 ClearGrasp masks; 113 test and 173 validation frames reported separately.
- [x] Standalone DA3 assessment; all 152 priors match historical hashes.
- [x] Fresh full-pipeline timing on four fixed frames, startup and warmup separate.
- [x] Integrated report draft, with editable Word and PDF exports.

## Needed to finalize the proposed scope

| Item | Owner / input | Completion criterion |
|---|---|---|
| ClearGrasp depth | Depth teammate | Publish identities, C/C2/D and controlled F/G records, coverage and analysis. Match full keys and separate test/validation. Review the documented GPU tolerance exception |
| Controlled depth and 3D examples | Shared, lab export | Save selected-frame output arrays and identities; recompute metrics; use genuine intrinsics for side-by-side maps and calibrated point clouds |
| Requested Depth Pro comparison | Team | Complete a fair comparison or explicitly describe it as unperformed. Instructor approval of a scope reduction is not recorded |
| Final report requirements | Course instructions / team | Confirm deadline, format, page limit and supplementary-material rules |
| Final scientific review | Both authors | Add received results, verify numbers, units, captions and citations, and remove draft status only when accurate |
| Final code handoff | Both authors | Run relevant checks, verify reproduction instructions and agree the branch/commit to submit. Preserve original data and records |

ClearGrasp depth is the current external dependency. It does not block drafting or offline verification. Depth on the 39 new TransCG scenes remains on hold. Full-dataset depth, SprayD, blending and grasp-success evaluation are not necessary for the declared core; do not claim they ran.

## Keep these qualifications

- The depth pilot also selected settings and is development evidence.
- The additional 39 scenes evaluate segmentation only.
- Predicted-mask AnchorD helps L515 and harms D435 in the pilot. The reference-mask L515 interval crosses zero; the mechanism is unresolved.
- Reference-fitted prior errors use scoring truth and are optimistic diagnostics.
- Four timing frames do not establish representative throughput.
- Using ClearGrasp data is distinct from executing its network.
- Old uncontrolled F/G values and figures are historical.

## Draft verification

The combined saved-artifact verifier passed on December 5, including 1,948 preserved TransCG mask artifacts, 3,040 controlled depth calls, 140 empty-mask pairs, expansion bootstrap summaries and the ClearGrasp/prior/timing supplement. The 15 ClearGrasp mask tests and 9 supplementary numerical tests passed. These are offline integrity and analysis checks, not fresh GPU inference.

The PDF draft has eight pages, two embedded figures and 23 clickable evidence/reference links. Source-relative links resolve; the exported Word document contains 11 editable tables. PDF page bounds were checked and the rendered layout reviewed. Word was checked structurally, without a separate Word application rendering. This review does not resolve the pending experimental scope or final course-format requirements.
