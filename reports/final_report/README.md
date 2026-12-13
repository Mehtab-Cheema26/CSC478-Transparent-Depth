# Scientific figures

The final paper is maintained and submitted separately. Its LaTeX sources,
bibliography and report-only checker are excluded from this code repository.
This directory retains four figures used to explain the completed experiments:

| Figure | Purpose |
|---|---|
| [Pipeline overview](figures/pipeline_overview.pdf) | Detection, segmentation, depth prior and grounding roles |
| [AnchorD mask effects](figures/anchord_mask_effect.pdf) | Controlled masking comparisons across cameras and datasets |
| [Background examples](figures/background_examples.pdf) | Clean RGB and mask overlays for the exploratory appearance analysis |
| [Corrected depth examples](figures/corrected_depth_examples.pdf) | Corrected-unit sensor, reference and method outputs |

Supporting evidence: [background analysis](../../results/background_analysis_v1/README.md),
[Depth Pro](../../results/depthpro/README.md),
[corrected timing](../../results/pipeline_timing_corrected_v1/README.md),
[corrected L515](../../results/transcg_metric_l515_v1/README.md), and
[calibrated illustrations](../../results/qualitative_corrected_v1/README.md).

The additional 39 TransCG scenes assess segmentation only. Background labels
describe appearance, not verified optical materials; textured support and
clutter coincide. These figures do not establish robot grasp performance or
independent background-depth accuracy. See [the findings](../../README.md#results)
for the current results and limitations.
