# Exploratory TransCG background analysis

All 152 original development camera frames, 13 scenes, 14 available method/prior
variants. No new neural inference, retuning or additional-scene depth runs.

| Appearance | Frames | Scenes |
|---|---:|---:|
| Patterned scenic graphics | 44 | 4 |
| Textured support with opaque clutter | 84 | 7 |
| Mixed marble-like/text designs | 24 | 2 |

Counts are camera-balanced. Single-pass visual coding used clean RGB sheets
without displayed per-frame outcomes, and annotations were frozen before the
outcome join. Aggregate findings were already known, so this is post-hoc
exploration, not prospective blinding or held-out confirmation.

On L515, AnchorD G-F is -0.664 [-0.859,-0.469] cm for patterned scenes and
+0.088 [-0.054,+0.224] cm for textured/cluttered scenes. D435 mean G-F is
positive in every group. These subgroup results do not replace the primary
whole-pilot inconclusive L515 comparison, -0.197 [-0.426,+0.016] cm.

There are no plain cases or independently verified transparent-background
labels. Texture and opaque clutter coincide, scene content differs, and no
second-rater agreement assessment was performed. No causal background effect
or transparent-background accuracy claim is justified. Mixed has only two
scenes, so no inferential interval is reported for it.

Run `python code/46_verify_background.py` (NumPy/pandas) to reproduce scalar
grouping, coverage, all 50 paired bootstrap comparisons and ten parent means.
It does not rescore raw arrays or alter archived receipts. The source snapshot
preserves collection/join/plot scripts with original workspace paths;
`46_verify_background.py` is the portable statistics check.

See the [clean RGB and mask examples](figures/background_examples.png) and
[exploratory contrast plot](figures/background_contrasts.png). CSVs retain
all A/B/C/C2/D/E0/E, five-seed AnchorD F/G, and Depth Pro raw/C/C2/D/E variants.
Coverage differs for some methods, so conditional errors must not be treated
as identical-support rankings. `acquisition.json` records pinned archive
revision, CRCs and image hashes; large original inputs are not checked in.

Dataset-derived examples: TransCG, Fang et al. 2022,
https://graspnet.net/transcg , CC BY-NC-SA 4.0,
https://creativecommons.org/licenses/by-nc-sa/4.0/ .
