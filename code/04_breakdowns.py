"""Breakdown tables + charts from a results CSV: by camera and by mask-area group. Usage: python 04_breakdowns.py <csv>"""
import sys, os, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import ROOT
from stats import scene_bootstrap, paired_diff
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
        if a in p and b in p:
            both = p[[a, b]].dropna(); f.write(f"- {a} beats {b}: {(both[a] < both[b]).mean():.1%} (n={len(both)})\n")
    # 95% confidence intervals, resampling whole scenes
    subsets = [("all", df), ("D435", df[df.camera == "D435"]), ("L515", df[df.camera == "L515"])]
    rows = []
    for name, sub in subsets:
        for m in order:
            x = sub[sub.method == m]
            mean, lo, hi, k = scene_bootstrap(x.mae * 100, x.scene)
            rows.append(dict(subset=name, method=m, mae_cm=mean, ci_low=lo, ci_high=hi, scenes=k))
    f.write(f"\n## MAE with 95% CI (cm), bootstrap over scenes\n{pd.DataFrame(rows).round(2).to_markdown(index=False)}\n")
    rows = []
    for name, sub in subsets:
        for a, b in [("C2","C"),("D","C2"),("E","E0"),("E","D"),("D","F"),("G","F")]:
            got = paired_diff(sub, a, b)
            if got is None: continue
            mean, lo, hi, k = scene_bootstrap(got[0] * 100, got[1])
            verdict = "inconclusive" if not (hi < 0 or lo > 0) else (f"{a} better" if hi < 0 else f"{b} better")
            rows.append(dict(subset=name, comparison=f"{a} - {b}", diff_cm=mean, ci_low=lo, ci_high=hi, verdict=verdict))
    f.write("\n## Paired MAE differences with 95% CI (cm); negative = first method better. "
            "Not corrected for multiple comparisons.\n" + pd.DataFrame(rows).round(2).to_markdown(index=False) + "\n")
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, cam in zip(ax, ["D435", "L515"]):
    s = df[df.camera == cam].groupby("method")["mae"].mean().loc[[m for m in order if m in df[df.camera==cam].method.unique()]]
    a.bar(s.index, s.values * 1000, color="#4477aa"); a.set_title(cam); a.set_xlabel("method")
ax[0].set_ylabel("MAE on glass pixels (mm)"); plt.tight_layout(); plt.savefig(os.path.join(out, f"{tag}_mae_by_camera.png"), dpi=150)
print(open(os.path.join(out, f"{tag}_breakdown.md")).read())
