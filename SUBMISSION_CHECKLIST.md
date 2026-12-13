# Submission closeout

- [x] Fixed TransCG segmentation pilot and frozen expansion with new scenes separate.
- [x] ClearGrasp masks and depth results; test and validation separate.
- [x] Controlled five-seed AnchorD comparisons and corrected L515 results.
- [x] Standalone DA3 diagnostic and corrected timing records/verification.
- [x] Depth Pro comparison within the simple methods, with its scope qualified.
- [x] Exploratory background baseline tables and several clean RGB examples.
- [x] Corrected-unit qualitative depth and calibrated cloud illustrations.
- [x] Updated LaTeX sources and offline verification commands.
- [ ] Compile using the original IEEE class/preamble and inspect final PDF.
- [ ] Both authors review claims, captions, citations, format and any page limit.
- [ ] Confirm the intended submission branch/commit and publish/submit it.

Supplementary Depth Pro E and one reference-mask D case use unequal support.
The report discloses this and does not claim identical-support superiority
from those comparisons. Common-support rescoring is required only if stronger
secondary accuracy claims are added. Primary predicted-mask D has full support.

Background annotations are single-pass, post-hoc appearance coding. Texture
and clutter coincide, mixed has only two scenes, and no plain/verified optical
transparent-background group is available. Do not describe this as a causal,
material-verified or independently held-out background benchmark.

Superseded exported drafts have been removed from the current tree. Use
[the current source](reports/final_report/README.md) for the rebuilt paper;
earlier report versions remain available in Git history.
