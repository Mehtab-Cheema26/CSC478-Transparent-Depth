# Current report and verified findings

The current paper source is [reports/final_report/main.tex](reports/final_report/main.tex).
It integrates corrected TransCG results, ClearGrasp, Depth Pro, background
analysis and corrected timing. Its compiled PDF/layout review remains pending.
Earlier PDF/Word exports are historical and may contain superseded L515 values.

| Comparison | Glass MAE finding | Scope |
|---|---|---|
| TransCG L515, global C to D | 5.155 to 3.817 cm; D-C -1.338 [-1.903,-0.827] cm | Corrected units, 76 development frames |
| TransCG L515, AnchorD G-F | -0.197 [-0.426,+0.016] cm, inconclusive | Five seeds, scene bootstrap |
| TransCG D435, AnchorD G-F | +1.438 [0.766,2.247] cm, worse | Retained controlled run |
| ClearGrasp G-F | Higher means in all folders; D435 test inconclusive | Test/validation separate, frame-bootstrap caveat |
| Depth Pro D minus DA3 D | +0.382 to +2.029 cm; all five intervals above zero | Same predicted masks and full scoring support; no Depth Pro/AnchorD run |
| Frozen masks on new 39 scenes | IoU 34.58%, 160/780 empty | Segmentation only |
| Corrected full-pipeline timing | Global D 0.365 s; AnchorD G 17.660 s | Four diagnostic frames; startup/warmup separate |

The exploratory background groups contain 44 patterned, 84 textured/cluttered
and 24 mixed frames. L515 G-F differs between these groups, but background,
clutter and scene content are confounded. No plain cases or independently
verified transparent-background labels are available. Group comparisons do
not override the primary full-pilot inference or establish causality.

## Supporting records

- [Background baseline tables, coverage, labels and examples](results/background_analysis_v1/README.md)
- [Depth Pro comparison and interval scope](results/depthpro/README.md)
- [Corrected L515 source/metadata/statistics](results/transcg_metric_l515_v1/README.md)
- [ClearGrasp depth results](results/cleargrasp_results/README.md)
- [Standalone prior and corrected timing guide](DA3_AND_RUNTIME_RESULTS.md)
- [Corrected-unit depth and calibrated point-cloud examples](results/qualitative_corrected_v1/README.md)
- [Offline reproduction](REPRODUCING.md)

Historical report text is preserved in
[reports/archive/before_20261212_REPORT.md](reports/archive/before_20261212_REPORT.md).
Reference-fitted diagnostics use scoring truth and are optimistic. Some
supplementary E/reference-mask Depth Pro comparisons have unequal scoring
support and are not evidence of identical-support superiority. ClearGrasp
per-pixel repeatability limitations remain disclosed. No robotic grasp-success
or independently verified background-depth performance is claimed.
