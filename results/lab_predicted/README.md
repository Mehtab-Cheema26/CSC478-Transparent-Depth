# Predicted-mask depth runs (152 frames, uncontrolled AnchorD)

Output of `05_run_all_da3.py` on the lab GPU with the masks `gdino_sam2_glass` and `gdino_sam2_glass_dilate3`, full resolution, `--skip-f`. The files are as received in `predicted_results.zip` (SHA-256 `ad13bfee0f0d71b459a010aa6fa5bd785a5b645c748aae45978f607bb29e4373`).

**How to use them**

- **Method D:** both CSVs were reproduced on 152/152 frames on 2026-11-30. The file hashes are in [d_provenance.json](../anchord_pilot_v1/d_provenance.json).
- **A, B, C, C2, E0 and E:** deterministic methods, unaffected by the AnchorD random state. They were not recalculated in that check.
- **G, and any comparison with F or G** in these CSVs, breakdown tables, charts and `predicted_study/`: **superseded.** AnchorD's random state was not controlled, and F came from the earlier oracle run. Use the [controlled pilot](../anchord_pilot_v1/) instead.

The original bytes are kept (see `.gitattributes`).
