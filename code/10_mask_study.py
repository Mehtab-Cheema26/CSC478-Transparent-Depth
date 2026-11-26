"""Compare mask conditions: oracle vs eroded / dilated / predicted masks.
Usage: python 10_mask_study.py [name ...]
Reads results/all_<name>.csv for each name (default: every results/all_*.csv) plus the oracle run, which also
supplies F (AnchorD uses no mask). Only frames present in EVERY condition are compared. Writes results/mask_study/."""
import os, sys, glob, json, re, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import ROOT
from stats import scene_bootstrap

R = os.path.join(ROOT, "results"); KEY = ["scene", "idx", "cam"]; METHODS = ["C2", "D", "E", "G"]
oracle_path = os.path.join(R, "lab", "all_oracle.csv")
if not os.path.exists(oracle_path):
    oracle_path = os.path.join(R, "all_oracle.csv")
oracle = pd.read_csv(oracle_path)
# new runs are written to results/; the committed lab runs live in results/lab/mask_runs/
RUN_DIRS = [R, os.path.join(R, "lab", "mask_runs")]
run_dir = lambda n: next((d for d in RUN_DIRS if os.path.exists(os.path.join(d, f"all_{n}.csv"))), R)
names = sys.argv[1:] or sorted({os.path.basename(p)[4:-4] for d in RUN_DIRS for p in glob.glob(os.path.join(d, "all_*.csv"))})
names = [n for n in names if n not in ("oracle", "gt")]
if not names:
    raise SystemExit("no mask-condition results found (results/all_<name>.csv)")
conds = {"oracle": oracle.assign(iou=1.0)}
for n in names:
    cfg_path = os.path.join(run_dir(n), f"all_{n}.config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    if cfg["scale"] != 1.0:
        raise SystemExit(f"all_{n} ran at scale {cfg['scale']}; the oracle run is full resolution, so they don't compare")
    conds[n] = pd.read_csv(os.path.join(run_dir(n), f"all_{n}.csv"))


def order_key(n):
    m = re.fullmatch(r"gt_(erode|dilate)(\d+)", n)
    if n == "oracle":
        return (0, 0, n)
    return (0, (-1 if m[1] == "erode" else 1) * int(m[2]), n) if m else (1, 0, n)


order = sorted(conds, key=order_key)
frames = {n: set(map(tuple, d[d.method == "D"][KEY].to_numpy())) for n, d in conds.items()}
common_frames = set.intersection(*frames.values())
dropped = len(set.union(*frames.values())) - len(common_frames)
keep = lambda d: d[[k in common_frames for k in map(tuple, d[KEY].to_numpy())]]
conds = {n: keep(d) for n, d in conds.items()}
F = conds["oracle"].query("method == 'F'").set_index(KEY).mae

table, diffs = [], []
for subset, cams in [("all", [1, 2]), ("D435", [1]), ("L515", [2])]:
    base = {m: conds["oracle"].query("method == @m and cam in @cams").set_index(KEY).mae for m in METHODS}
    for n in order:
        d = conds[n][conds[n].cam.isin(cams)]
        per = {m: d[d.method == m].set_index(KEY).mae for m in METHODS}
        table.append(dict(subset=subset, condition=n, mask_iou=d[d.method == "D"].iou.mean(),
                          F=F[F.index.get_level_values("cam").isin(cams)].mean() * 100,
                          **{m: per[m].mean() * 100 for m in METHODS}))
        pairs = [("G - F", per["G"], F), ("D - C2", per["D"], per["C2"])]
        if n != "oracle":
            pairs += [(f"{m} - {m} with oracle mask", per[m], base[m]) for m in ("D", "G")]
        for label, a, b in pairs:
            x = (a - b).dropna()
            mean, lo, hi, _ = scene_bootstrap(x * 100, x.index.get_level_values("scene"))
            diffs.append(dict(subset=subset, condition=n, comparison=label, diff_cm=mean, ci_low=lo, ci_high=hi,
                              clear="yes" if (hi < 0 or lo > 0) else "no"))
table = pd.DataFrame(table); diffs = pd.DataFrame(diffs)
out = os.path.join(R, "mask_study"); os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "mask_study.md"), "w") as f:
    f.write(f"Frames compared: {len(common_frames)} (dropped because missing from some condition: {dropped}). "
            "Errors are MAE in cm on ground-truth glass pixels.\n\n## MAE by mask condition\n"
            + table.round(3).to_markdown(index=False)
            + "\n\n## Paired differences, 95% CI (cm), bootstrap over scenes; negative = first is better. "
              "Not corrected for multiple comparisons.\n" + diffs.round(2).to_markdown(index=False) + "\n")
fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, subset in zip(axs, ["all", "D435", "L515"]):
    t = table[table.subset == subset].set_index("condition").loc[order]
    for m, color in zip(METHODS, ["#4477aa", "#1f4e8c", "#228833", "#d9531e"]):
        ax.plot(range(len(order)), t[m], marker="o", label=m, color=color)
    ax.plot(range(len(order)), t.F, ls="--", color="#f0a060", label="F (no mask)")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=9)
    ax.set_title(subset, loc="left"); ax.set_ylabel("MAE on glass (cm)"); ax.set_ylim(bottom=0)
axs[0].legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(out, "mask_study.png"), dpi=150)
print(table.round(2).to_string(index=False))
print(f"frames compared: {len(common_frames)}, dropped: {dropped}; wrote {out}")
