"""Breakdown tables + charts from a results CSV: by camera and by mask-area group. Usage: python 04_breakdowns.py <csv>"""
import sys, os, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import ROOT
csv = sys.argv[1]; df = pd.read_csv(csv); tag = os.path.splitext(os.path.basename(csv))[0]
out = os.path.join(ROOT, "results"); df["camera"] = df["cam"].map({1: "D435", 2: "L515"})
df["area"] = pd.qcut(df["mask_frac"], 3, labels=["small mask", "medium mask", "large mask"])
cols = ["rmse", "mae", "rel", "d105", "d110", "d125"]
order = [m for m in ["A", "B", "C", "C2", "D", "E0", "E", "F", "G"] if m in df.method.unique()]
with open(os.path.join(out, f"{tag}_breakdown.md"), "w") as f:
    f.write(f"## Overall\n{df.groupby('method')[cols].mean().loc[order].round(4).to_markdown()}\n")
    for g in ("camera", "area"):
        f.write(f"\n## By {g}\n{df.groupby([g,'method'], observed=True)[cols].mean().round(4).to_markdown()}\n")
    p = df.pivot_table(index=["scene", "idx", "cam"], columns="method", values="mae")
    f.write("\n## Paired win-rate (lower MAE)\n")
    for a, b in [("C2","C"),("D","C2"),("E","E0"),("E","D"),("G","F")]:
        if a in p and b in p: f.write(f"- {a} beats {b}: {(p[a]<p[b]).mean():.1%} (n={p[[a,b]].dropna().shape[0]})\n")
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, cam in zip(ax, ["D435", "L515"]):
    s = df[df.camera == cam].groupby("method")["mae"].mean().loc[[m for m in order if m in df[df.camera==cam].method.unique()]]
    a.bar(s.index, s.values * 1000, color="#4477aa"); a.set_title(cam); a.set_xlabel("method")
ax[0].set_ylabel("MAE on glass pixels (mm)"); plt.tight_layout(); plt.savefig(os.path.join(out, f"{tag}_mae_by_camera.png"), dpi=150)
print(open(os.path.join(out, f"{tag}_breakdown.md")).read())
