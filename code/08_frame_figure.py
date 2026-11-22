import os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
d = np.load(os.path.join(ROOT, "results", "figures", "frame.npz")); gt, mask, sen = d["gt"], d["mask"], d["sen"]
ys, xs = np.where(mask); m = 90; y0, y1, x0, x1 = max(ys.min()-m, 0), min(ys.max()+m, gt.shape[0]), max(xs.min()-m, 0), min(xs.max()+m, gt.shape[1])
cr = lambda a: a[y0:y1, x0:x1]; T = mask & (gt > 0)
vals = gt[T]; vmin, vmax = np.percentile(vals, 1) - .1, np.percentile(vals, 99) + .15
cm = plt.get_cmap("turbo").copy(); cm.set_bad("black")
def dep(ax, a, t):
    ax.imshow(np.ma.masked_invalid(np.where(cr(a) > 0, cr(a), np.nan)), cmap=cm, vmin=vmin, vmax=vmax); ax.set_title(t, fontsize=10); ax.axis("off")
def err(ax, a, t):
    e = np.abs(a - gt); e = np.where(T, e, np.nan); ax.imshow(cr(np.where(mask, 0, np.nan)), cmap="gray", vmin=0, vmax=1, alpha=.15)
    im = ax.imshow(np.ma.masked_invalid(cr(e)), cmap="magma_r", vmin=0, vmax=.4); ax.set_title(t, fontsize=10); ax.axis("off"); return im
mae = lambda a: np.nanmean(np.abs(a - gt)[T & np.isfinite(a)]) * 100
fig, axs = plt.subplots(3, 4, figsize=(14, 9.6))
axs[0, 0].imshow(cr(d["rgb"])); axs[0, 0].set_title("1. RGB image", fontsize=10)
ov = cr(d["rgb"]).copy(); mm = cr(mask); ov[mm] = (0.5 * ov[mm] + 0.5 * np.array([255, 60, 60])).astype(np.uint8); axs[0, 1].imshow(ov); axs[0, 1].set_title("2. Glass mask (red)", fontsize=10)
dep(axs[0, 2], sen, "3. Raw sensor depth (black = no reading)"); dep(axs[0, 3], gt, "4. Ground truth depth")
for a in axs[0]: a.axis("off")
cap = {"C": "C: no masking", "D": "D: masked fit + output", "F": "F: AnchorD", "G": "G: AnchorD + mask"}
for j, k in enumerate(["C", "D", "F", "G"]):
    dep(axs[1, j], d[k], f"{cap[k]}\nglass error {mae(d[k]):.1f} cm"); im = err(axs[2, j], d[k], "absolute error on glass")
fig.colorbar(im, ax=axs[2], fraction=.02, pad=.01, label="error (m)")
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(vmin, vmax)); fig.colorbar(sm, ax=axs[:2], fraction=.02, pad=.01, label="depth (m)")
plt.suptitle("One real frame (TransCG scene 41, L515): the glass objects, each method's depth, and its error", x=.01, ha="left", fontsize=12)
plt.savefig(os.path.join(ROOT, "results", "figures", "fig_frame.png"), dpi=110, bbox_inches="tight")
print({k: round(mae(d[k]), 1) for k in ["A", "C", "C2", "D", "E0", "E", "F", "G"] if k in d.files}, "mask frac", round(mask.mean(), 3))
