"""Charts for the project document, from the lab results CSV. Writes PNGs to results/figures/."""
import os, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import ROOT
O = os.path.join(ROOT, "results", "figures"); os.makedirs(O, exist_ok=True)
df = pd.read_csv(os.path.join(ROOT, "results", "lab", "all_oracle.csv")); df["camera"] = df.cam.map({1: "D435", 2: "L515"})
df["area"] = pd.qcut(df.mask_frac, 3, labels=["small", "medium", "large"])
ORDER = ["A", "B", "C", "C2", "D", "E0", "E", "F", "G"]
NAME = {"A": "A raw sensor", "B": "B inpainting", "C": "C global fit, no mask", "C2": "C2 global, mask output", "D": "D global, mask fit + output",
        "E0": "E0 patch-wise, no mask fit", "E": "E patch-wise, mask fit", "F": "F AnchorD", "G": "G AnchorD + mask"}
COL = {"A": "#8a8f98", "B": "#8a8f98", "C": "#4477aa", "C2": "#4477aa", "D": "#1f4e8c", "E0": "#66bb88", "E": "#228833", "F": "#f0a060", "G": "#d9531e"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
mae = lambda d: d.groupby("method").mae.mean().reindex(ORDER) * 100   # cm

# 1. overall
s = mae(df); fig, ax = plt.subplots(figsize=(8, 4.2))
y = np.arange(len(s))[::-1]; ax.barh(y, s.values, color=[COL[m] for m in s.index])
for yi, v in zip(y, s.values): ax.text(v + .15, yi, f"{v:.1f}", va="center")
ax.set_yticks(y); ax.set_yticklabels([NAME[m] for m in s.index]); ax.set_xlabel("Mean absolute error on glass pixels (cm), lower is better")
ax.set_title("Masking the sensor output helps; masking inside AnchorD does not", loc="left", fontsize=12)
plt.tight_layout(); plt.savefig(f"{O}/fig_overall.png"); plt.close()

# 2. by camera
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, cam in zip(axs, ["D435", "L515"]):
    s = mae(df[df.camera == cam]); x = np.arange(len(s)); ax.bar(x, s.values, color=[COL[m] for m in s.index])
    for xi, v in zip(x, s.values): ax.text(xi, v + s.max() * .015, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(s.index); ax.set_title(f"{cam}", loc="left"); ax.set_ylabel("MAE on glass (cm)"); ax.set_ylim(0, s.max() * 1.32)
axs[0].text(.98, .95, "raw sensor already accurate:\nany masking loses information", transform=axs[0].transAxes, ha="right", va="top", fontsize=9)
axs[1].text(.02, .95, "raw sensor fails:\nmasking removes the bad readings", transform=axs[1].transAxes, ha="left", va="top", fontsize=9)
plt.suptitle("The two cameras behave in opposite ways", x=.01, ha="left", fontsize=12); plt.tight_layout(); plt.savefig(f"{O}/fig_camera.png"); plt.close()

# 3. by mask area (F vs G, plus D and E)
fig, ax = plt.subplots(figsize=(8, 4.2)); ms = ["D", "E", "F", "G"]; w = .2
g = df[df.method.isin(ms)].groupby(["area", "method"], observed=True).mae.mean().unstack() * 100
for i, m in enumerate(ms):
    b = ax.bar(np.arange(3) + (i - 1.5) * w, g[m].values, w, color=COL[m], label=NAME[m])
    for xi, v in zip(np.arange(3) + (i - 1.5) * w, g[m].values): ax.text(xi, v + .15, f"{v:.1f}", ha="center", fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{a} mask" for a in g.index]); ax.set_ylabel("MAE on glass (cm)"); ax.set_ylim(0, 14); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
ax.set_title("AnchorD + mask (G) falls apart on large masks", loc="left", fontsize=12); plt.tight_layout(); plt.savefig(f"{O}/fig_area.png"); plt.close()

# 4. paired win-rates
p = df.pivot_table(index=["scene", "idx", "cam"], columns="method", values="mae")
pairs = [("C2", "C", "mask the output (C2 vs C)"), ("D", "C2", "also mask the fit (D vs C2)"), ("E", "E0", "patch-wise: mask the fit (E vs E0)"), ("E", "D", "patch-wise vs global (E vs D)"), ("G", "F", "AnchorD + mask vs AnchorD (G vs F)")]
v = [(p[a] < p[b]).mean() * 100 for a, b, _ in pairs]; fig, ax = plt.subplots(figsize=(8, 3.4)); y = np.arange(len(v))[::-1]
ax.barh(y, v, color=["#4477aa", "#4477aa", "#228833", "#228833", "#d9531e"]); ax.axvline(50, color="k", lw=1, ls="--")
for yi, x in zip(y, v): ax.text(x + 1, yi, f"{x:.0f}%", va="center")
ax.set_yticks(y); ax.set_yticklabels([l for *_, l in pairs]); ax.set_xlim(0, 100); ax.set_xlabel("% of the 152 frames where the first method has lower error (50% = no difference)")
ax.set_title("Frame-by-frame wins", loc="left", fontsize=12); plt.tight_layout(); plt.savefig(f"{O}/fig_winrate.png"); plt.close()

# 5. pipeline diagram
fig, ax = plt.subplots(figsize=(11, 3.6)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 3.6)
def box(x, y, w, h, t, c, tc="k"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=c, ec="#333", lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9.5, color=tc)
arr = lambda a, b, c, d: ax.annotate("", xy=(c, d), xytext=(a, b), arrowprops=dict(arrowstyle="->", lw=1.3))
box(.1, 1.4, 1.5, .8, "RGB image", "#eef2f7"); box(.1, .2, 1.5, .8, "Raw sensor depth\n(wrong on glass)", "#f7e3e3")
box(2.4, 2.4, 2.1, .9, "Depth Anything 3 Mono\n(relative depth guess)", "#dbe7f5"); box(2.4, 1.2, 2.1, .9, "Grounding DINO + SAM 2\n(glass mask M)", "#dbe7f5")
box(5.3, 1.3, 2.3, 1.2, "Align guess to sensor\nfit on trusted pixels only\n(outside M)", "#fde3cf"); box(8.3, 1.3, 1.2, 1.2, "Fuse:\nsensor outside M,\nguess inside M", "#e1f2e6"); box(9.8, 1.4, 1.1, 1.0, "Corrected\nmetric depth", "#eef2f7")
arr(1.6, 1.8, 2.4, 2.8); arr(1.6, 1.8, 2.4, 1.65); arr(4.5, 2.85, 5.3, 2.2); arr(4.5, 1.65, 5.3, 1.8); arr(1.6, .6, 5.3, 1.5); arr(7.6, 1.9, 8.3, 1.9); arr(9.5, 1.9, 9.8, 1.9)
ax.text(5.5, 3.3, "No network is trained: all models are pretrained and frozen", fontsize=9, style="italic", color="#444")
plt.tight_layout(); plt.savefig(f"{O}/fig_pipeline.png"); plt.close(); print("ok", os.listdir(O))
