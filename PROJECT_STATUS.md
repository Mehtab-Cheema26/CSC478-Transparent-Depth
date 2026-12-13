# Project completion status

Current evidence as of December 12, 2026. The paper is maintained separately;
the repository contains code, experiment records, findings and scientific
figures. Historical L515 experiment records are retained for verification
and do not support current physical-distance claims.

| Work | Status | Evidence |
|---|---|---|
| Three prompts, two dilation settings | Complete | 152-frame segmentation pilot |
| Frozen mask expansion | Complete | 1,036 frames / 52 scenes, new 39 separate |
| Empty-mask diagnostics | Complete for 14 pilot empties | Detector trace, preserved masks |
| DA3/global/AnchorD pilot | Complete for declared development sample | Retained D435, corrected L515; five-seed control |
| Camera-specific depth conversion | Corrected | D435 /1000, L515 /4000 for both sensor/reference |
| ClearGrasp masks and depth | Complete | 286 masks, 4,290 AnchorD calls and 4,004 simple-method records |
| Depth Pro comparison | Complete within simple methods | Five reporting groups; no Depth Pro/AnchorD claim |
| Standalone prior check | Complete | Corrected L515 diagnostics, preserved DA3 hashes |
| Corrected full-pipeline timing | Complete diagnostic | 24 measured calls, two warmups, offline verifier |
| Background analysis | Complete exploratory appearance analysis | 152 frames, frozen labels, baseline/coverage tables; no verified transparent-background evaluation |
| Controlled depth/cloud illustrations | Available | Corrected-unit examples and calibrated cloud previews, not manipulation evaluation |
| Report scientific integration | Updated separately | Depth Pro, backgrounds, correct units and limitations included; source excluded from code submission |
| Rebuilt final PDF | Pending | Compile original IEEE template and inspect layout/citations |
| Submission branch agreement/publication | Pending | Both authors confirm the intended commit and complete submission |

The optional broader depth evaluation on the 39 additional TransCG scenes,
SprayD, blending, independently controlled background experiments and robot
grasp-success evaluation are not performed or claimed. Verified transparent
background labels are unavailable. Coverage limitations and ClearGrasp
numerical-control failures remain disclosed. Earlier detailed proposal audits
remain available in Git history.
