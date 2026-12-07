# Person A and depth-experiment handoff

**December 6 unit correction:** see [TRANSCG_DEPTH_UNITS_AUDIT.md](TRANSCG_DEPTH_UNITS_AUDIT.md). Historical TransCG L515 used `/1000` instead of `/4000`, so its physical depth findings are provisional. Preserve old records and use a separately identified corrected protocol before new L515 depth exports or final claims.

Current on December 1, 2026. The TransCG mask pipeline, mask-quality pilot, frozen expansion, pilot empty-mask diagnosis, predicted-mask depth experiments and controlled AnchorD pilot are complete. The full proposal is not: [PROJECT_STATUS.md](PROJECT_STATUS.md) records the cross-dataset and qualitative gaps.

## Frozen mask interface

Primary predicted masks: `masks/gdino_sam2_glass_dilate3/<scene>_<idx>_<cam>.png`. Secondary undilated masks: `masks/gdino_sam2_glass/`. Each image is single-channel uint8, 1280 × 720, with 0 for background and 255 for predicted glass. Valid all-black predictions must remain in the experiment.

Prompt glass; radius 3, elliptical 7 × 7 kernel; box threshold 0.30 and text threshold 0.25. Checkpoint revisions and software are recorded in each mask folder and the frozen expansion protocol. Do not retune against the additional scenes or replace the original `manifest.json`.

| Mask study | Scope | Finding |
|---|---|---|
| Three prompts, two dilation settings | 152 frames / 13 scenes | Glass + radius 3: IoU 43.43%, precision 83.67%, recall 45.64% |
| Frozen expansion | 1,036 frames / 52 scenes | New-39 IoU 34.58%; 160/780 predictions empty |
| Pilot empty-mask trace | 14 empties + two controls | No retained DINO box in all 14 empties; every final mask reproduced |

The 912 pilot and 1,036 expansion PNGs are 1,948 artifacts across conditions, not distinct source images. All 152 repeated pilot masks match the originals pixel for pixel.

## Completed depth pilot

The current F/G evidence is [results/anchord_pilot_v1/](results/anchord_pilot_v1/): 152 frames × five seeds × four conditions = 3,040 calls, with the same original DA3 caches and frozen masks. Radius-3 predicted G minus F is +1.44 cm [0.77, 2.25] on D435 and −1.55 cm [−2.50, −0.73] on L515. Lower is better. The oracle and direct predicted-versus-oracle L515 intervals include zero; no superiority of predicted masks or isolated causal mechanism is established.

The earlier A–E depth results remain useful. All prior uncontrolled F/G comparisons are historical. Read [REPORT.md](REPORT.md), [ANCHORD_CONTROLS.md](ANCHORD_CONTROLS.md) and [the recorded protocol](controls/anchord_pilot_v1/PROTOCOL.md) before interpreting any table.

## Verification and reproduction

```bash
python code/18_verify_mask_handoff.py
python code/23_verify_project.py
```

The first checks all saved masks and the original control cases. The second also verifies the completed depth pilot, actual JAX keys, diagnostic traces and expansion summaries using CPU only. See [REPRODUCING.md](REPRODUCING.md) for the offline suites and analysis-copy workflow.

Original raw data, model weights and caches remain machine-local. Dataset directories and venvs may belong to different lab checkouts/accounts. Reuse known inputs; do not install over a working environment or regenerate priors merely to inspect results.

## Ownership and next steps

Person A owns mask integration, acquisition, mask evaluation and diagnosis. Person B owns depth alignment, the AnchorD control harness and depth experiments. Shared work is report integration and deciding how to address the remaining proposal commitments. The current report and illustrated PDF include the completed pilot rather than treating it as pending.

December 6 update: ClearGrasp masks and depth comparisons, standalone DA3 diagnostics and end-to-end timing are complete and integrated into [REPORT.md](REPORT.md). The [ClearGrasp depth analysis](results/cleargrasp_results/README.md) preserves separate test/validation results, frame-bootstrap caveats and failed GPU pixel controls. The next lab task remains a short declared qualitative export with full arrays and actual intrinsics. The instructor-requested Depth Pro comparison also remains unresolved. Keep the 39-scene depth expansion on hold. Historical single-run commands do not replace the controlled runner.
