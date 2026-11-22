# CSC 478 Project: How It Works and Results So Far

Status as of 2026-11-22 (Weeks 1-2, oracle masks).

## The problem and the idea

Depth cameras return wrong or missing depth on glass, because light passes through and the sensor reports the wall or table behind it. This project tests whether ignoring the sensor's readings inside a glass mask gives better depth, with no network trained on transparent objects.

The pipeline has four steps, all using pretrained models:

1. **Monocular depth (Depth Anything 3 Mono):** guesses depth for every pixel from the RGB image alone. The shape is plausible but the units are arbitrary.
2. **Mask (Grounding DINO + SAM 2):** finds the glass objects. In Weeks 1 and 2 we used the dataset's ground-truth masks to test the idea without segmentation errors.
3. **Alignment:** fits a scale and shift so the monocular guess matches the sensor in metres. The change we test is fitting only on pixels outside the mask, so wrong glass readings cannot bias the fit.
4. **Fusion:** keep the real sensor depth where it is trusted and use the aligned guess inside the glass.

The comparison point is AnchorD (Dorer et al., 2026), a published method that does the alignment patch by patch with a factor-graph optimizer and trusts every sensor pixel, including the glass ones.

![Pipeline: RGB and sensor depth go in; a monocular guess and a glass mask feed an alignment that fits only on trusted pixels; fusion gives corrected depth](results/figures/fig_pipeline.png)

## One real frame, step by step

This is one L515 frame from TransCG scene 41, cropped around three glass objects that cover 8% of the image. It is a single example, not a typical frame: on the L515 overall, AnchorD with the mask (14.4 cm) is only slightly better than plain AnchorD (14.9 cm).

The raw sensor depth (panel 3) is missing detail on the glass and does not match the ground truth (panel 4). The top-right cup is rendered as a flat blob at the wrong depth.

On glass pixels the errors are 16.8 cm for the unmasked global fit (C), 6.5 cm for the masked global fit (D), 19.2 cm for AnchorD (F), and 6.5 cm for AnchorD with the mask (G). In the error maps, darker means worse: AnchorD is dark across the cup, and removing the glass readings (G) clears it, which fits those readings being the cause.

![Walkthrough on one L515 frame: RGB, glass mask, raw sensor depth, ground truth, the depth from methods C, D, F and G, and their error maps](results/figures/fig_frame.png)

## Results on 152 frames

All results use ground-truth glass masks, Depth Anything 3 Mono, and 152 frames from 13 TransCG test scenes, scored only on glass pixels. Lower error is better. Full tables: [results/lab/all_oracle_breakdown.md](results/lab/all_oracle_breakdown.md).

### Overall

Masking the sensor depth in the output (C2, D, E) cuts error from about 10.9 cm to about 7.4 cm, but masking inside AnchorD (G) makes it worse than plain AnchorD (F).

![Bar chart of mean absolute error on glass pixels for methods A to G](results/figures/fig_overall.png)

### By camera

The D435 and L515 fail on glass in different ways, so the same change helps one and hurts the other. Raw depth (A) is best on the D435 and poor on the L515.

![Two bar charts of error by method, one for the D435 camera and one for the L515](results/figures/fig_camera.png)

### By mask size

The more of the image the glass covers, the more AnchorD with the mask suffers: 8.6 cm against 5.2 cm for plain AnchorD on the largest third of frames.

![Grouped bars of error for methods D, E, F and G across small, medium and large masks](results/figures/fig_area.png)

### Frame-by-frame wins

The wins show how consistent each effect is, not only its average. Masking inside AnchorD (G vs F) wins on 35% of frames. Masking the output (C2 vs C) is a coin flip at 49%, so its gain on average comes from a minority of frames with large corrupted readings.

![Percentage of frames where each masked method beats its unmasked counterpart](results/figures/fig_winrate.png)

## Takeaways, caveats and what is left

Our main hypothesis, that masking improves AnchorD, did not hold overall: AnchorD with the mask (G) has 9.7 cm error against 8.7 cm for plain AnchorD (F), and wins on only 35% of frames. Our simpler masked methods beat AnchorD on glass pixels.

- **Camera matters most.** On the D435 the raw depth on glass is already accurate (0.8 cm error), so any masking loses information. On the L515 the raw depth fails (20.9 cm) and masking cuts error to 12.0 cm (method D).
- **Most of the gain is from masking the output, not the fit.** Dropping the corrupted sensor depth from the result (C to C2) takes error from 10.9 to 7.7 cm. Also masking the fit (C2 to D) adds only 0.3 cm and wins on 43% of frames.
- **Masking the fit does help when alignment is local.** Patch-wise with a masked fit (E) beats patch-wise without (E0) on 60% of frames, 7.4 cm against 9.5 cm.
- **AnchorD breaks on large masks.** G reaches 8.6 cm against 5.2 cm for F, probably because blanking a large region leaves nothing to anchor on. This is our interpretation, not a tested result.

**Caveats.** Masks are ground truth, not yet predicted. There are 152 frames from 13 scenes with no confidence intervals, and frames in a scene are correlated. Method A is scored only where the sensor returns a value. Our patch-wise method is a simplified version we wrote, not AnchorD's factor graph. We do not yet know why the D435 raw depth is so accurate on this dataset.

**Still to do.**

- [ ] Bootstrap confidence intervals over scenes
- [ ] Week 3: Grounding DINO + SAM 2 masks, then rerun D, E, F and G with them
- [ ] Mask-quality study with eroded and dilated masks
- [ ] SprayD for background accuracy, and the ClearGrasp test set
- [ ] Week 4: point clouds and the written report
