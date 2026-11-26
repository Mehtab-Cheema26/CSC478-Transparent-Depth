"""Check that the updated code reproduces the earlier oracle run: compare results/<name>.csv (run with
--mask-dir ../masks/gt) against the saved oracle results on the same frames. Usage: python check_preflight.py <name>"""
import os, sys, pandas as pd
from common import ROOT

R = os.path.join(ROOT, "results")
ref_path = next((p for p in (os.path.join(R, "all_oracle.csv"), os.path.join(R, "lab", "all_oracle.csv"))
                 if os.path.exists(p)), None)
if ref_path is None:
    raise SystemExit("PREFLIGHT FAILED: no oracle results (results/all_oracle.csv) to compare against")
KEY = ["scene", "idx", "cam", "method"]
new = pd.read_csv(os.path.join(R, f"{sys.argv[1]}.csv")).set_index(KEY)
ref = pd.read_csv(ref_path).set_index(KEY)
missing = new.index.difference(ref.index)
if len(new) == 0 or len(missing):
    raise SystemExit(f"PREFLIGHT FAILED: {len(new)} new rows, {len(missing)} of them not in {ref_path}")
diff = (new.mae - ref.loc[new.index, "mae"]).abs() * 1000   # mm
worst = diff.groupby("method").max()
print("largest MAE difference from the earlier run, by method (mm):"); print(worst.round(3).to_string())
if worst.max() > 1.0:
    raise SystemExit("PREFLIGHT FAILED: differs by more than 1 mm, so new runs would not be comparable with the baseline")
print("PREFLIGHT OK")
