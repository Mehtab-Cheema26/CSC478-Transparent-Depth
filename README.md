# Mask-Aware Metric Depth Grounding for Transparent Objects (CSC 478)

Training-free test of whether ignoring sensor depth inside a transparent-object mask improves monocular depth grounding (Depth Anything 3 Mono + AnchorD) on TransCG.

## Person A handoff

Person A's 152-frame pilot pipeline, three-prompt comparison at dilation radii 0 and 3, and failure analysis are on the `masks` branch. **Person B should start with [PERSON_A_HANDOFF.md](PERSON_A_HANDOFF.md).** It identifies the final masks, summarizes the results and implementation choices, and provides the depth-run continuation commands. The detailed mask-method report section is in [MASK_RESULTS.md](MASK_RESULTS.md). The pilot's statistical sufficiency for broader claims remains to be established.

The illustrated findings report is available as a [PDF](reports/Person_A_Findings.pdf) and an [editable Word document](reports/Person_A_Findings.docx), with charts, camera comparisons, and captioned failure examples.

The separate `masks-52-scenes` branch now contains the completed **1,036-frame, 52-scene mask expansion**, retaining the pilot artifacts. On the 39 new scenes, mean IoU is **34.58%**, recall is **36.16%**, and **160/780** predictions are empty. Read [EXPANDED_MASK_RESULTS.md](EXPANDED_MASK_RESULTS.md) or the illustrated [PDF](reports/Person_A_Expanded_Findings.pdf) and [Word report](reports/Person_A_Expanded_Findings.docx). The all-52 mean IoU is 36.65%; the 152 repeated pilot predictions match their originals pixel for pixel. [EXPANSION_PLAN.md](EXPANSION_PLAN.md) records the frozen settings and lab procedure. New depth runs remain on hold pending review of the pilot predicted-mask comparisons. The marker fixture question is tracked in [MARKER_AUDIT.md](MARKER_AUDIT.md).

Person B has supplied the 152-frame predicted-mask depth runs for radii 0 and 3. Comparisons involving AnchorD F/G remain provisional because random initialization was not controlled between conditions. The next step is the [pilot mask preservation and control handoff](PILOT_MASK_CONTROLS.md), with 14 verified empty cases and a four-frame smoke list. `python code/18_verify_mask_handoff.py` checks all 1,948 preserved mask PNGs and the control files using CPU only. Keep depth evaluation on the 39 new scenes on hold.

The separate `mask-diagnostics` branch contains the completed [fixed-setting pilot DINO/SAM diagnosis](MASK_DIAGNOSTICS.md). All 14 pilot empties had strongest query scores below the 0.30 box threshold, so SAM was never called. All 16 diagnostic masks, including two nonempty controls, reproduced the originals exactly. The updated [illustrated PDF](reports/Person_A_Expanded_Findings.pdf) and [Word report](reports/Person_A_Expanded_Findings.docx) include the score chart, trace overlays and provisional AnchorD status. The 188 expanded-set empties have not all been traced.

## Layout
- `code/`: pipeline, alignment methods (A, B, C, C2, D, E0, E), batch runner, breakdowns, figure scripts
- `results/lab/`: full run (152 frames, methods A-G, oracle masks, DA3 Mono): `all_oracle.csv`, breakdown tables, chart
- `results/figures/`: figures used in the project document
- `manifest.json`: the 152-frame subset (TransCG test split, scenes 41, 42, 45, 47-49, 91, 94-99)
- `REPORT.md`: illustrated write-up of the method and results so far
- `LAB_RUNBOOK.md`: setup, execution and result checks for the lab GPU batch

## Not in the repo (download / install separately)
- TransCG dataset (place scenes under `transcg-data-5/transcg`, `transcg-data-10/transcg`, metadata under `transcg-info/transcg`)
- `third_party/`: clone [AnchorD](https://github.com/robot-learning-freiburg/AnchorD) (GPLv3) and [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3), and use Python 3.12 with JAX 0.7.1

For the existing 152-frame manifest, use the [selective dataset downloader](DATASET_ACQUISITION.md).
It fetches only the required 608 PNGs and metadata (about 0.332 GB), without saving the full ZIPs or regenerating the manifest.

## Run

For the current Week 3 comparison, use the committed 152-frame `manifest.json`.

```
cd code
python 05_run_all_da3.py --device cuda --out all_oracle   # A-G with DA3 + oracle masks
python 04_breakdowns.py ../results/all_oracle.csv
```
Status: Weeks 1-2 oracle results, confidence intervals and mask-edge study are saved (`results/lab/mask_study/`, per-frame runs in `results/lab/mask_runs/`). Person A's 152-frame pilot covers all three prompts at radii 0 and 3, and the 1,036-frame mask expansion is complete. The final pilot masks remain in `masks/gdino_sam2_glass_dilate3/`; see [mask results](MASK_RESULTS.md). Person B has supplied the predicted-mask pilot depth runs. Next: controlled AnchorD initialization checks and repeated-seed comparisons, with expanded depth evaluation still on hold. See [pilot controls](PILOT_MASK_CONTROLS.md).

### Experiments with other masks
Methods read the mask from `--mask-dir`; **scoring always uses the ground-truth glass pixels.** Run from `code/` (full resolution):
```
bash run_mask_study.sh                                                      # eroded/dilated ground-truth masks
python 05_run_all_da3.py --device cuda --mask-dir ../masks/gdino_sam2_glass_dilate3 --skip-f   # final predicted masks
python 10_mask_study.py                                                     # compare every condition with the oracle run
```
These commands record the original single-run workflow. `--skip-f` borrows F from the earlier oracle run, whose random initialization was not matched to G. F/G differences from this workflow are provisional; use the [controlled pilot checklist](PILOT_MASK_CONTROLS.md) and fresh controlled F results for the repeated-seed comparison. `python test_stats.py` checks the bootstrap and mask loading.

## Week 3 work split

### Note for Person A (2026-11-26)
The experiments code and mask-edge results are on `main`, so pull before you start.
- Save your masks as `masks/<method>/<scene>_<idx>_<cam>.png`: one per frame in the manifest, single-channel, 1280x720, nonzero = glass.
- If you find no glass in a frame, still save an all-black mask.
- The earlier edge test found little change for method D; its AnchorD G comparisons remain provisional because initialization was not controlled. Details are in [REPORT.md](REPORT.md#what-if-the-mask-edges-are-wrong).
- Let's agree on one dilation amount, used for every method, before testing your masks.

**Shared interface:** predicted masks are saved as `masks/<method>/<scene>_<idx>_<cam>.png`, one per manifest frame, 1280x720, nonzero = glass. `<method>` is a name such as `gdino_sam2` or `gt_dilate5`.

### Person A: real masks
1. Set up Grounding DINO + SAM 2 and run them on the 152 manifest frames; compare text prompts ("glass", "transparent bottle", "plastic cup") against ground truth.
2. Dilate masks by a few pixels.
3. Score masks against ground truth: IoU, precision, recall, per camera.
4. Collect failure cases (windows or reflections detected, glass missed).
5. Write masks to the shared folder. Needs the lab GPU.

### Person B: experiments with masks
1. Add `--mask-dir` to `code/05_run_all_da3.py` so masks are read from disk instead of ground truth.
2. Mask-quality study from ground-truth masks eroded and dilated by different amounts (no dependency on Person A).
3. Bootstrap confidence intervals over scenes in `code/04_breakdowns.py`.
4. Rerun D, E, F and G with Person A's masks and regenerate tables and charts.

### Shared
- Report sections: A writes the mask pipeline and mask-quality results; B writes experiments, confidence intervals and the F vs G analysis.
- Optional extras (SprayD, ClearGrasp, point clouds) after the core works.

### Avoiding collisions
- Separate files per person; `05_run_all_da3.py` and `04_breakdowns.py` are B's.
- One branch each (`masks`, `experiments`), merge at the end of the week; `git pull` before pushing.
- One person on the lab GPU at a time for long runs.

### Timeline
- Day 1: agree the interface; A starts segmentation setup; B adds `--mask-dir` and eroded/dilated masks.
- Days 2-3: A produces and scores masks; B runs the perturbed-mask study and confidence intervals.
- Day 4: B reruns D, E, F, G with A's real masks.
- Day 5: combine results, start the report.
