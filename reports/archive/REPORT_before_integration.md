# Historical report snapshot

Retained December 1, 2026 before consolidation. The current report is [REPORT.md](../../REPORT.md). Uncontrolled F/G results and mask-edge conclusions in this snapshot are historical observations, not current controlled evidence. Original numerical files and figures are unchanged.

# CSC 478 Project: How It Works and Results So Far

**Update, 2026-11-30:** AnchorD's random initialization was not controlled in the runs dated 2026-11-26 below. **All their numbers, figures and conclusions involving F or G are superseded** by the controlled repeated-seed pilot in the next section. A–E are unaffected by that initialization issue. The dated results and figures are retained as the original evidence.

## Predicted masks and controlled AnchorD (2026-11-30)

The same 152 frames, with Grounding DINO + SAM 2 masks (prompt "glass", 3-pixel dilation). AnchorD F and G were each run with five seeds, using the same random key for F and G on each frame. Errors are glass MAE in cm, scored on ground-truth glass pixels; lower is better. Method details, all conditions and per-seed values: [ANCHORD_CONTROLS.md](../../ANCHORD_CONTROLS.md#pilot-results).

| Method | D435 | L515 |
|---|---:|---:|
| C: global fit, sensor kept | 1.04 | 20.66 |
| D: mask-aware global fit, predicted mask | 1.67 | 15.34 |
| D with reference mask | 2.70 | 11.99 |
| F: AnchorD, no mask | 2.39 | 15.07 |
| G: AnchorD, predicted mask | 3.83 | 13.53 |
| G with reference mask | 4.95 | 14.89 |

- **G − F, the main AnchorD comparison:** +1.44 [+0.77, +2.25] on D435 (masking is worse) and −1.55 [−2.50, −0.73] on L515 (masking is better). Brackets are 95% scene-bootstrap intervals; all five seeds agree in sign.
- **The reference mask did not reproduce the L515 gain:** G − F was −0.19 [−2.63, +2.68]. So the predicted-mask gain is not evidence that removing exactly the glass readings helps AnchorD. We have not established why.
- **D against AnchorD with predicted masks:** on D435, D is better than F by 0.72 [0.29, 1.13] cm. On L515, D and F show no clear difference (+0.27 [−1.04, +1.61]), and G is better than D by 1.82 [0.46, 3.22] cm.
- **D against C with predicted masks:** the mask-aware fit and fusion lower L515 error by 5.31 [3.37, 7.49] cm and raise D435 error by 0.63 [0.37, 0.94] cm.

There is no single best method across both cameras. These are 13 pilot scenes; secondary comparisons are not corrected for multiple comparisons.

## Earlier results with reference masks (2026-11-26)

Weeks 1-2 with oracle masks, confidence intervals and the mask-edge study. The F and G values below are superseded.

## The problem and the idea

Depth cameras return wrong or missing depth on glass, because light passes through and the sensor reports the wall or table behind it. This project tests whether ignoring the sensor's readings inside a glass mask gives better depth, with no network trained on transparent objects.

The pipeline has four steps, all using pretrained models:

1. **Monocular depth (Depth Anything 3 Mono):** guesses depth for every pixel from the RGB image alone. The shape is plausible but the units are arbitrary.
2. **Mask (Grounding DINO + SAM 2):** finds the glass objects. In Weeks 1 and 2 we used the dataset's ground-truth masks to test the idea without segmentation errors.
3. **Alignment:** fits a scale and shift so the monocular guess matches the sensor in metres. The change we test is fitting only on pixels outside the mask, so wrong glass readings cannot bias the fit.
4. **Fusion:** keep the real sensor depth where it is trusted and use the aligned guess inside the glass.

The comparison point is AnchorD (Dorer et al., 2026), a published method that does the alignment patch by patch with a factor-graph optimizer and trusts every sensor pixel, including the glass ones.

![Pipeline: RGB and sensor depth go in; a monocular guess and a glass mask feed an alignment that fits only on trusted pixels; fusion gives corrected depth](../../results/figures/fig_pipeline.png)

## One real frame, step by step

This is one L515 frame from TransCG scene 41, cropped around three glass objects that cover 8% of the image. It is a single example, not a typical frame: on the L515 overall, AnchorD with the mask (14.4 cm) is only slightly better than plain AnchorD (14.9 cm).

The raw sensor depth (panel 3) is missing detail on the glass and does not match the ground truth (panel 4). The top-right cup is rendered as a flat blob at the wrong depth.

On glass pixels the errors are 16.8 cm for the unmasked global fit (C), 6.5 cm for the masked global fit (D), 19.2 cm for AnchorD (F), and 6.5 cm for AnchorD with the mask (G). In the error maps, darker means worse: AnchorD is dark across the cup, and removing the glass readings (G) clears it, which fits those readings being the cause.

![Walkthrough on one L515 frame: RGB, glass mask, raw sensor depth, ground truth, the depth from methods C, D, F and G, and their error maps](../../results/figures/fig_frame.png)

## Results on 152 frames

All results use ground-truth glass masks, Depth Anything 3 Mono, and 152 frames from 13 TransCG test scenes, scored only on glass pixels. Lower error is better. Full tables: [results/lab/all_oracle_breakdown.md](../../results/lab/all_oracle_breakdown.md).

### Overall

Masking the sensor depth in the output (C2, D, E) cuts error from about 10.9 cm to 7.4-7.7 cm. Masking inside AnchorD (G) has a higher average error than plain AnchorD (F), but over all frames that difference is within the uncertainty (see below).

![Bar chart of mean absolute error on glass pixels for methods A to G](../../results/figures/fig_overall.png)

### By camera

The D435 and L515 fail on glass in different ways, so the same change helps one and hurts the other. Raw depth (A) is best on the D435 and poor on the L515.

![Two bar charts of error by method, one for the D435 camera and one for the L515](../../results/figures/fig_camera.png)

### By mask size

The more of the image the glass covers, the more AnchorD with the mask suffers: 8.6 cm against 5.2 cm for plain AnchorD on the largest third of frames.

![Grouped bars of error for methods D, E, F and G across small, medium and large masks](../../results/figures/fig_area.png)

### Frame-by-frame wins

The wins show how consistent each effect is, not only its average. Masking inside AnchorD (G vs F) wins on 35% of frames. Masking the output (C2 vs C) is a coin flip at 49%, so its gain on average comes from a minority of frames with large corrupted readings.

![Percentage of frames where each masked method beats its unmasked counterpart](../../results/figures/fig_winrate.png)

### How certain are these differences?

95% confidence intervals from resampling the 13 scenes (not individual frames). A negative difference means the first method has lower error. They are not corrected for multiple comparisons. Full table: [results/lab/all_oracle_breakdown.md](../../results/lab/all_oracle_breakdown.md).

| Comparison | All frames (cm) | D435 (cm) | L515 (cm) |
|---|---|---|---|
| G - F (mask inside AnchorD) | +0.97 [-0.25, 2.40], unclear | +2.46 [1.60, 3.35], F better | -0.52 [-3.01, 2.29], unclear |
| C2 - C (mask the output) | -3.19 [-4.58, -1.91], C2 better | +0.98 [0.78, 1.19], C better | -7.37 [-10.02, -4.89], C2 better |
| D - C2 (also mask the fit) | -0.31 [-0.67, 0.04], unclear | +0.68 [0.40, 0.97], C2 better | -1.30 [-2.05, -0.64], D better |
| E - E0 (mask the patch-wise fit) | -2.12 [-3.07, -1.27], E better | +0.55 [0.24, 0.88], E0 better | -4.80 [-6.71, -3.14], E better |
| D - F (our global method vs AnchorD) | -1.33 [-2.21, -0.57], D better | +0.27 [-0.21, 0.72], unclear | -2.93 [-4.58, -1.47], D better |

## What if the mask edges are wrong?

We shrank (eroded) and grew (dilated) the ground-truth masks by 3, 7 and 15 pixels and reran the same 152 frames. Methods saw the altered mask; scoring still used the true glass pixels. F uses no mask, so it does not change. Mean mask overlap with the truth (IoU) ranged from 0.94 at 3 px to 0.68 (shrunk 15 px) and 0.76 (grown 15 px). Full tables: [results/lab/mask_study/mask_study.md](../../results/lab/mask_study/mask_study.md).

![Error on glass for C2, D, E, G and F as the mask goes from shrunk to grown, for all frames, the D435 and the L515](../../results/lab/mask_study/mask_study.png)

Error on glass in cm (lower is better):

| Camera, method | Shrunk 15 px | Shrunk 7 px | Exact | Grown 7 px | Grown 15 px |
|---|---|---|---|---|---|
| L515, D | 14.19 | 12.82 | 11.99 | 12.08 | 12.20 |
| L515, E | 16.52 | 14.69 | 12.51 | 12.13 | 12.14 |
| L515, G | 14.17 | 14.46 | 14.40 | 15.08 | 15.43 |
| D435, D | 2.10 | 2.42 | 2.70 | 2.74 | 2.75 |
| D435, E | 1.58 | 1.74 | 2.21 | 2.71 | 2.74 |
| D435, G | 3.97 | 4.47 | 4.89 | 5.10 | 5.15 |

F is 14.92 on the L515 and 2.43 on the D435.

- **On the L515, a mask that is too small costs D much more than one that is too big.** Shrinking by 7 px adds 0.83 cm [0.49, 1.15]; growing by 15 px adds 0.21 cm [0.09, 0.33]. E shows the same pattern in its averages (no interval computed). A likely reason, not tested, is that a small mask lets bad glass-edge readings back in.
- **The effect of masking the fit (D vs C2) keeps its direction at every mask size.** On the L515 D is better by 0.65 to 1.30 cm; on the D435 it is worse by 0.39 to 0.73 cm; both are clear at every size. Over all frames it is unclear at every size.
- **On the D435, smaller masks give lower error for D, E and G,** which fits its glass readings being fairly accurate here.
- **Growing the mask widens G's gap to F.** Over all frames G - F is unclear with the exact mask but G is clearly worse when grown by 7 px (+1.41 cm [0.14, 3.00]) or 15 px (+1.61 cm [0.33, 3.08]). On the L515 it stays unclear at every size.

This tests only edges that are too tight or too loose, not missed objects or false detections. "Clear" means the 95% interval excludes zero; there are many comparisons, uncorrected, from 13 scenes. The dilation used with predicted masks should be fixed beforehand and shared by all methods, not picked per method from these test results.

## Takeaways, caveats and what is left

*The AnchorD (F and G) statements in this section and the sections above it, dated 2026-11-26, are superseded by the controlled pilot at the top.*

We found no evidence that masking improves AnchorD. Over all frames, G has 9.7 cm error against 8.7 cm for F and wins on only 35% of frames, but the interval for the mean difference includes zero. On the D435, G is clearly worse. On the L515, we cannot tell them apart. Our masked global method (D) has lower error than AnchorD on glass pixels overall and on the L515.

- **Camera matters most.** On the D435 the raw depth on glass is already accurate (0.8 cm error), so any masking loses information. On the L515 the raw depth fails (20.9 cm) and masking cuts error to 12.0 cm (method D).
- **Most of the gain is from masking the output, not the fit.** Dropping the corrupted sensor depth from the result (C to C2) takes error from 10.9 to 7.7 cm. Also masking the fit (C2 to D) adds only 0.3 cm overall, which is not a clear difference. On the L515 alone it is clear (1.3 cm).
- **Masking the fit does help when alignment is local.** Patch-wise with a masked fit (E) beats patch-wise without (E0) on 60% of frames, 7.4 cm against 9.5 cm.
- **AnchorD with the mask does worse on large masks.** On the largest third of frames G averages 8.6 cm against 5.2 cm for F (no interval computed for this subset). Our guess, not tested, is that blanking a large region leaves too little to anchor on.

**Caveats.** Masks are ground truth, not yet predicted. There are 152 frames from only 13 scenes, so the confidence intervals are approximate. Method A is scored only where the sensor returns a value. Our patch-wise method is a simplified version we wrote, not AnchorD's factor graph. We do not yet know why the D435 raw depth is so accurate on this dataset.

**Still to do.**

- [x] Bootstrap confidence intervals over scenes
- [x] Week 3: Grounding DINO + SAM 2 masks, then rerun D, E, F and G with them (F and G repeated under controlled seeds)
- [x] Mask-quality study with eroded and dilated masks
- [ ] SprayD for background accuracy, and the ClearGrasp test set
- [ ] Week 4: point clouds and the written report
