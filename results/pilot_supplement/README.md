# Controlled pilot supplementary summaries

Added December 1, 2026 from the completed pilot; no new inference.

**Historical supplement:** these plots and tables summarize the original pilot. Their L515 values use the superseded decoding and are not current physical-depth claims. Use the [corrected L515 analysis](../transcg_metric_l515_v1/README.md). The original numerical outputs remain unchanged.

The frozen primary comparison remains radius-3 G minus F, separately by camera. These extra metrics and mask-area groups are descriptive.

`all_metrics.csv` averages seeds within frames, then gives every frame equal weight. MAE and RMSE are in metres; REL is unitless; delta and coverage values are fractions.

`mask_area_contrasts.csv` reports primary paired differences in cm within reference-area tertiles computed from 152 unique frames. Whole-scene intervals within these post-hoc groups are pointwise and uncorrected for multiple comparisons.

`call_runtime.csv` describes saved AnchorD call durations, including the first call. It does not measure end-to-end system latency.

![Controlled camera results](controlled_camera_mae.png)

![Primary differences by seed](primary_seed_differences.png)
