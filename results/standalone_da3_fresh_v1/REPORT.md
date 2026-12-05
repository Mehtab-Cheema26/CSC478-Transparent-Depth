# Standalone DA3 prior checks

Cache kind: fresh. 152 development frames; no sensor values copied into outputs.

Sensor-aligned priors use the existing depth-space affine fitter.
Reference-affine values fit to the scoring reference itself: diagnostic only, not deployable accuracy.
Oracle-excluded sensor alignment uses reference masks. Background is not independently evaluated.

| Camera | Frames | Sensor-all MAE (cm) | Oracle-excluded MAE (cm) | Reference-affine MAE (cm) | Mean Spearman | Undefined |
|---|---:|---:|---:|---:|---:|---:|
| D435 | 76 | 2.022 | 2.703 | 1.463 | 0.8485 | 0 |
| L515 | 76 | 13.291 | 11.992 | 5.669 | 0.9189 | 0 |
| overall | 152 | 7.656 | 7.347 | 3.566 | 0.8837 | 0 |

Inspect coverage, fitted parameters and the constant-reference diagnostic in the CSV/JSON.
A low reference-fitted error alone does not establish useful geometry; a flat reference can be fitted by a constant.

This is a separately generated diagnostic cache, not a claimed reproduction of historical F/G results.
