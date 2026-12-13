# Controlled AnchorD pilot (`pilot_v1`): results

152 frames, seeds 0–4, conditions `F`, `G:gdino_sam2_glass_dilate3`, `G:gdino_sam2_glass` and `G:oracle`, full resolution on an RTX 4080. Protocol: [PROTOCOL.md](https://github.com/Mehtab-Cheema26/CSC478-Transparent-Depth/blob/e2be214e312885d5d0e3cefac657164cba0f17db/controls/anchord_pilot_v1/PROTOCOL.md). Original numerical analysis: [analysis.md](analysis.md).

**Units:** the L515 values in this historical pilot are superseded by the [corrected L515 analysis](../transcg_metric_l515_v1/README.md). Its D435 results remain the retained controlled comparison.

| File | Contents |
|---|---|
| `analysis.md` | Per-camera tables: per-seed means, paired differences with scene-bootstrap intervals, depth coverage |
| `paired.csv` | Per-frame, per-seed paired differences in cm |
| `rows.jsonl` | One record per call: key, initial scale and bias, input hashes, mask scores, metrics, runtime |
| `identity.json`, `inputs.json` | Code, AnchorD, settings, versions, device and input file hashes |
| `runlog.jsonl`, `pilot_log.txt` | Start record (one start, no resume) and console log |
| `lab_pip_freeze.txt` | Package list of the lab environment, saved after the run |
| `d_provenance.json` | Result of recalculating the earlier D files on 2026-11-30 |
| `d_results/all_oracle.csv` | Exact bytes of the oracle file that was verified. The predicted-mask files are in [../lab_predicted/](../lab_predicted) |

In `runlog.jsonl` and `pilot_log.txt` the lab home folder is written as `~`.

**Checks after the run.** All 3,040 planned units are present once, with finite MAE and coverage and no failure record. AnchorD source, solver settings, versions, device, XLA flags and inference code hashes equal those of the passing GPU control run. The frame list equals the frozen manifest, all 304 predicted-mask files match the committed ones, and every key follows the declared rule. In all 140 frame, seed and G condition cases with an empty mask, G had the same inputs as F and an MAE within the declared tolerance. All three D files were reproduced on 152/152 frames, with a largest MAE difference of about 1e-15 m. The oracle file has no mask columns; see the protocol for what was compared.

**Reproduce the tables** from `code/`, on a copy of this folder because the script rewrites `analysis.md` and `paired.csv`:

```bash
python 21_analyze_anchord_pilot.py --run COPY \
  --d-results oracle=COPY/d_results/all_oracle.csv \
  gdino_sam2_glass_dilate3=../results/lab_predicted/all_gdino_sam2_glass_dilate3.csv \
  gdino_sam2_glass=../results/lab_predicted/all_gdino_sam2_glass.csv
```
