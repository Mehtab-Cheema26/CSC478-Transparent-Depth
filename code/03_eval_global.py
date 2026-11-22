"""Week 1-2: evaluate A,B,C,C2,D on transparent pixels with ORACLE masks. Writes results/global_oracle.csv
Usage: python 03_eval_global.py [mono_tag] [space inv|depth]"""
import json, sys, os, numpy as np, pandas as pd, cv2
from tqdm import tqdm
from common import *
from align import *
tag = sys.argv[1] if len(sys.argv) > 1 else "Depth-Anything-V2-Small-hf"
space = sys.argv[2] if len(sys.argv) > 2 else "inv"
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
rows = []
for r in tqdm(json.load(open(os.path.join(ROOT, "manifest.json")))):
    fr = load_frame(r["scene"], r["idx"], r["cam"])
    mde = np.load(os.path.join(CACHE, tag, f"{r['scene']}_{r['idx']}_{r['cam']}.npy"))
    mde = cv2.resize(mde, fr["sen"].shape[::-1], interpolation=cv2.INTER_LINEAR)
    T = fr["mask"] & (fr["gt"] > 0)
    res, _ = run_methods(mde, fr["sen"], fr["mask"], space)
    if res is None: continue
    pw = run_patchwise(mde, fr["sen"], fr["mask"], space)
    if pw: res.update(pw)
    for m, pred in res.items():
        mt = metrics(pred, fr["gt"], T)
        if mt: rows.append(dict(**r, method=m, mask_frac=float(fr["mask"].mean()),
                                cov=float(np.isfinite(pred[T]).mean()), **mt))
df = pd.DataFrame(rows); df.to_csv(os.path.join(ROOT, "results", f"global_oracle_{tag}.csv"), index=False)
pd.set_option("display.width", 200)
print(df.groupby("method")[["rmse", "mae", "rel", "d105", "d110", "d125", "cov"]].mean().round(4))
print("\nper camera (MAE):"); print(df.pivot_table(index="method", columns="cam", values="mae").round(4))
# paired win-rates
p = df.pivot_table(index=["scene", "idx", "cam"], columns="method", values="mae")
for a, b in [("D", "C2"), ("C2", "C"), ("D", "C"), ("E", "E0"), ("E", "D")]:
    print(f"{a} beats {b} on {(p[a] < p[b]).mean():.1%} of frames")
