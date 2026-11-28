# Pilot empty-mask diagnosis

Reviewed November 28, 2026. This is a diagnostic rerun of all 14 known empty predictions in the original 152-frame pilot, plus two nonempty controls. No new-scene depth evaluation or model tuning was performed.

## What produced the empty outputs?

All 14 empty cases had **zero retained Grounding DINO boxes** and therefore never invoked SAM. Their strongest raw query scores ranged from **0.191323 to 0.298015**, below the frozen **0.30 box threshold**. DINO scores are model scores, not calibrated probabilities of correctness.

The pinned [Transformers 4.57.1 postprocessor](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/grounding_dino/processing_grounding_dino.py) computes each query's maximum sigmoid token score and retains it only if `score > threshold`. Text-label extraction follows box filtering. These frames fail the box-score filter before text labels or SAM can affect the result.

| Example | Strongest query score | Retained boxes | Final foreground pixels |
|---|---:|---:|---:|
| Empty `94_90_2` | 0.191323 | 0 | 0 |
| Empty `41_107_2` | 0.278402 | 0 | 0 |
| Empty `45_220_1` | 0.295156 | 0 | 0 |
| Empty `91_120_2` | 0.298015 | 0 | 0 |
| Nonempty control `41_216_1` | 0.533170 | 3 | 63,673 |
| Nonempty control `41_216_2` | 0.418302 | 1 | 34,104 |

The controls produced masks, but their reported recalls were only 49.59% and 42.95%. Their success at producing foreground does not establish complete coverage or SAM accuracy in other cases.

## Evidence and verification

- [All 16 detector-score rows](detector_scores.csv)
- [Audit results](audit.json)
- [SHA-256 inventory of all 120 original trace files](source_sha256.json)
- [Original run metadata and completed case records](raw/run.json)
- [Original environment and checkpoint revisions](raw/versions.json)
- [Original per-frame summary](raw/SUMMARY.md)

The local audit checked matching frame sets and records across run JSON, case JSON and CSV; exact frozen settings and recorded model revisions; mask dimensions and binary values; per-box mask unions; radius-3 dilation; and pixelwise equality of every final mask with the preserved primary pilot mask. All checks passed. The lab pre-run and post-run verifiers also passed for all 1,948 preserved mask PNGs and frozen manifests/configurations.

The transferred `raw/` files are stored byte for byte; Git text conversion is disabled for this evidence so the SHA-256 inventory also applies after checkout on Windows.

Raw RGB and reference-mask files were not transferred with this trace folder. Their hashes are recorded in the case metadata and the lab verified the selected inputs against the acquisition receipt. IoU, precision and recall are retained from the consistent original records; this local review did not recompute them from reference pixels.

## Visual review

The first 14 panels are empty cases; the last two are nonempty controls. In the coverage sheet, green means reference-only, yellow overlap and red prediction-only. Thus the entirely green reference regions in empty examples show missed regions, not successful predictions. Attached fixtures remain included in the released references.

![Reference coverage and final predictions](coverage_contact_sheet.jpg)

The detector sheet shows retained boxes in yellow. The score printed above each image is the strongest raw query score, including when no box was retained.

![Detector boxes and strongest raw query scores](detector_contact_sheet.jpg)

## Interpretation limits and next steps

This explains the observed processing path and immediate box rejection for all known pilot empties. It does not establish why the model assigned low scores, whether unretained candidate boxes were correctly located, or whether lowering a threshold would improve overall segmentation. Clutter and steep viewing angles are visible but have not been isolated as causal factors. The 14 cases were deliberately selected because their masks were empty; they do not estimate a new failure rate.

No retained-box/entirely-empty-SAM outcome occurred here. That does not prove SAM is accurate generally or explain incomplete coverage in other frames. Historical intermediate outputs are unavailable, so these conclusions concern the rerun, whose 16 final masks all reproduced the saved outputs exactly. The 188 expanded-set empty outputs have not all been traced.

Keep the frozen mask settings and existing results unchanged. This diagnostic work is complete for pilot empties. Any future tuning should use a separate development protocol; these observations do not resolve the separate AnchorD seed-control issue or release the hold on depth evaluation of the 39 new scenes.
