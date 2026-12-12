# Corrected-unit qualitative illustrations

Fixed diagnostic frames 41/216/D435 and 41/216/L515, seed zero, from the
reviewed 72-call corrected-unit smoke. These are illustrative cases, not
five-seed cohort averages or independently held-out validation.

- [D435 depth and glass error](41_216_1_depth_and_error.png)
- [L515 depth and glass error](41_216_2_depth_and_error.png)
- [D435 calibrated cloud previews](41_216_1_point_clouds.pdf)
- [L515 calibrated cloud previews](41_216_2_point_clouds.pdf)

Original full-image F/G arrays were saved on the GPU and pixel-rescored in
the local smoke review. Global D in the depth previews is a separate CPU fit
with frozen settings. All depth panels within a frame share a scale, and
error uses the reference-glass region with a fixed range. Old text in original
receipts about pending work describes the collection date, not current status.

Point clouds use released intrinsics and a four-pixel sampling stride. Axes
are camera X right, Y down, Z forward in metres. Reference masks select the
display region only after inference. Shared reference-derived view bounds
clip previews, with visible/total counts labelled; full PLYs retain every
exported sampled positive point. These are not robot/world-frame reconstructions
or a manipulation benchmark. The 12 input cloud-file hashes verify before
preview rendering; see cloud_preview_review.json and original_export_review.json.

Full saved arrays/PLYs remain with the lab/local handoff. Given that reviewed
export directory, regenerate previews with:

```bash
python code/48_plot_saved_clouds.py --source PATH_TO_REVIEWED_EXPORT --out NEW_PREVIEW_FOLDER
```

Source assets: TransCG, Fang et al. 2022, https://graspnet.net/transcg ,
CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/ .
