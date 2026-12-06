"""ClearGrasp results: AnchorD F against G, and the simple methods A-E, per folder.
Usage: python 36_analyze_cleargrasp.py
Reads results/cleargrasp_anchord/{f_seeds0-4,g_pred_seeds0-4,g_oracle_seeds0-4} and results/cleargrasp_simple/*.csv.
Writes results/cleargrasp_results/: README.md, per_frame.csv, summary.csv, paired.csv, by_area.csv, by_iou.csv.
Checks first that the three AnchorD runs share code, AnchorD, solver, versions, device and input files, and that every
run is complete and finite. Frame-level numbers: each frame's MAE is averaged over its 5 seeds, then frames are averaged.
Intervals resample frames (ClearGrasp has no scene labels), so they are probably too narrow. Deterministic (bootstrap seed 0)."""
import argparse, json, os
import numpy as np, pandas as pd
from common import ROOT

A = os.path.join(ROOT, "results", "cleargrasp_anchord")
RUNS = {"F": "f_seeds0-4", "Gp": "g_pred_seeds0-4", "Go": "g_oracle_seeds0-4"}
SAME = ("manifest_sha256", "code_sha256", "anchord", "solver", "versions", "device", "key_rule", "scale", "uncontrolled")
MASK = "cleargrasp_glass_dilate3"
OUT = os.path.join(ROOT, "results", "cleargrasp_results")
GROUPS = [("D415 test", "real-test/d415"), ("D435 test", "real-test/d435"), ("D435 val", "real-val/d435"),
          ("D435 all", "d435"), ("All", None)]


def load(run):
    path = os.path.join(A, run)
    rows = pd.DataFrame([json.loads(l) for l in open(os.path.join(path, "rows.jsonl")) if l.strip()])
    return rows, json.load(open(os.path.join(path, "identity.json"))), json.load(open(os.path.join(path, "inputs.json")))


def raw_inputs(inputs):
    return {k: {x: v for x, v in d.items() if not x.startswith("mask:")} for k, d in inputs.items()}


def check(runs, frames=None):
    if frames is None:
        with open(os.path.join(ROOT, "cleargrasp_manifest.json")) as source:
            frames = json.load(source)["frames"]
    expected_keys = {f"cg_{r['split']}_{r['camera']}_{r['id']}" for r in frames}
    expected_units = {(key, seed) for key in expected_keys for seed in range(5)}
    ident = {k: runs[k][1] for k in runs}
    for k in ("Gp", "Go"):
        bad = [s for s in SAME if ident[k][s] != ident["F"][s]]
        if bad:
            raise SystemExit(f"{RUNS[k]} differs from the F run in {bad}")
        if raw_inputs(runs[k][2]) != raw_inputs(runs["F"][2]):
            raise SystemExit(f"{RUNS[k]}: raw input files differ from the F run")
    expected_conditions = {"F": "F", "Gp": "G:" + MASK, "Go": "G:oracle"}
    for k, (rows, identity, inputs) in runs.items():
        actual = set(zip(rows.frame_key, rows.seed))
        if len(rows) != len(expected_units) or actual != expected_units:
            raise SystemExit(f"{RUNS[k]}: frame/seed coverage differs from the frozen manifest")
        if set(inputs) != expected_keys or identity["seeds"] != list(range(5)):
            raise SystemExit(f"{RUNS[k]}: input keys or declared seeds differ")
        if identity["conditions"] != [expected_conditions[k]] or set(rows.condition) != {expected_conditions[k]}:
            raise SystemExit(f"{RUNS[k]}: wrong condition")
        numeric = rows[["mae", "rmse", "rel", "d105", "d110", "d125", "cov", "n"]]
        if not np.isfinite(numeric.to_numpy()).all() or (numeric < 0).any().any():
            raise SystemExit(f"{RUNS[k]}: invalid depth metrics")
        if not ((rows["n"] > 0) & (rows["cov"] == 1)).all():
            raise SystemExit(f"{RUNS[k]}: missing scored depth; investigate before comparing means")
        if not ((rows.rmse + 1e-10 >= rows.mae) & (rows.d105 <= rows.d110) &
                (rows.d110 <= rows.d125) & (rows.d125 <= 1)).all():
            raise SystemExit(f"{RUNS[k]}: inconsistent depth metrics")
    counts = [runs[k][0].set_index(["frame_key", "seed"])["n"].sort_index() for k in runs]
    if not all(counts[0].equals(value) for value in counts[1:]):
        raise SystemExit("AnchorD conditions do not share scoring pixel counts")
    return ident["F"]["device"]


def frame_table(runs):
    per_seed = lambda rows, c: rows.set_index(["frame_key", "seed"])[c]
    t = pd.concat([per_seed(runs[k][0], "mae").rename(k) for k in runs], axis=1).groupby("frame_key").mean()
    simple = {m: pd.read_csv(os.path.join(ROOT, "results", "cleargrasp_simple", f"{m}.csv")) for m in ("oracle", MASK)}
    info = simple[MASK][simple[MASK].method == "D"].set_index("frame_key")[
        ["split", "camera", "mask_frac", "pred_mask_frac", "iou"]]
    t = t.join(info)
    t["folder"] = t.split + "/" + t.camera
    t["empty_mask"] = t.pred_mask_frac == 0
    for m, tag in (("oracle", "ref"), (MASK, "pred")):
        w = simple[m].pivot_table(index="frame_key", columns="method", values="mae")
        t = t.join(w.add_prefix(f"{tag}_"))
    t["sensor_cov"] = simple["oracle"][simple["oracle"].method == "A"].set_index("frame_key")["cov"]
    t["seed_range_F"] = runs["F"][0].groupby("frame_key").mae.agg(lambda x: x.max() - x.min())
    t["seed_range_Gp"] = runs["Gp"][0].groupby("frame_key").mae.agg(lambda x: x.max() - x.min())
    return t


def select(t, g):
    return t if g is None else (t[t.camera == "d435"] if g == "d435" else t[t.folder == g])


def boot(x, rng, n=10000):
    x = np.asarray(x, float)
    b = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def md(df, fmt="{:.2f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def main():
    runs = {k: load(v) for k, v in RUNS.items()}
    device = check(runs)
    t = frame_table(runs)
    rng = np.random.default_rng(0)
    cm = lambda x: x * 100

    cols = [("Raw sensor*", "ref_A"), ("C", "pred_C"), ("D, ref. masks", "ref_D"), ("D, pred. masks", "pred_D"),
            ("E, pred. masks", "pred_E"), ("F", "F"), ("G, pred. masks", "Gp"), ("G, ref. masks", "Go")]
    summary = pd.DataFrame([dict(Folder=n, Frames=len(select(t, g)), **{c: cm(select(t, g)[k].mean()) for c, k in cols})
                            for n, g in GROUPS])
    summary["Frames"] = summary.Frames.astype(int)
    pairs = [("G(pred) - F", "Gp", "F"), ("G(ref) - F", "Go", "F"), ("G(pred) - D(pred)", "Gp", "pred_D"),
             ("D(pred) - F", "pred_D", "F"), ("F - C", "F", "pred_C")]
    paired = []
    for n, g in GROUPS:
        q = select(t, g)
        for label, a, b in pairs:
            m, lo, hi = boot(cm(q[a] - q[b]), rng)
            paired.append(dict(Folder=n, Comparison=label, Mean_cm=m, CI_low=lo, CI_high=hi,
                               Share_first_lower=float((q[a] < q[b]).mean())))
    paired = pd.DataFrame(paired)

    t["area"] = pd.qcut(t.mask_frac, 3, labels=["small", "medium", "large"])
    by_area = t.groupby("area", observed=True).apply(lambda q: pd.Series(dict(
        Frames=len(q), Mean_glass_fraction=q.mask_frac.mean(), F_cm=cm(q.F.mean()), G_pred_minus_F_cm=cm((q.Gp - q.F).mean()),
        G_ref_minus_F_cm=cm((q.Go - q.F).mean())))).reset_index()
    by_area["Frames"] = by_area.Frames.astype(int)
    by_folder_area = t.groupby(["folder", "area"], observed=True).apply(lambda q: pd.Series(dict(
        Frames=len(q), G_ref_minus_F_cm=cm((q.Go - q.F).mean())))).reset_index()
    t["iou_bin"] = pd.cut(t.iou, [-0.01, 0.5, 0.7, 0.85, 1.0]).astype(str)
    by_iou = t.groupby("iou_bin").apply(lambda q: pd.Series(dict(Frames=len(q), G_pred_minus_F_cm=cm((q.Gp - q.F).mean())))).reset_index()
    by_iou["Frames"] = by_iou.Frames.astype(int)

    empty = t[t.empty_mask]
    nonempty = t[~t.empty_mask]
    ne = boot(cm(nonempty.Gp - nonempty.F), rng)
    os.makedirs(OUT, exist_ok=True)
    t.drop(columns=["iou_bin"]).to_csv(os.path.join(OUT, "per_frame.csv"))
    summary.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    paired.to_csv(os.path.join(OUT, "paired.csv"), index=False)
    pd.concat([by_area.assign(Folder="all"), by_folder_area.rename(columns={"folder": "Folder"})]).to_csv(
        os.path.join(OUT, "by_area.csv"), index=False)
    by_iou.to_csv(os.path.join(OUT, "by_iou.csv"), index=False)

    def table(labels):
        p = paired[paired.Comparison.isin(labels)].copy()
        p["95% interval"] = [f"[{a:+.2f}, {b:+.2f}]" for a, b in zip(p.CI_low, p.CI_high)]
        p["Mean (cm)"] = [f"{v:+.2f}" for v in p.Mean_cm]
        p["First is better on"] = [f"{v:.0%} of frames" for v in p.Share_first_lower]
        return p[["Folder", "Comparison", "Mean (cm)", "95% interval", "First is better on"]]

    text = f"""# ClearGrasp results

Glass MAE in cm on the 286 real ClearGrasp frames (D415 test 90, D435 test 23, D435 val 173), scored on the dataset's glass
mask where the reference depth is valid. AnchorD F and G are averaged over seeds 0-4 within each frame first. Made by
`code/36_analyze_cleargrasp.py`. Device: {device['kind']}, XLA flags `{device['xla_flags']}`.

The three AnchorD runs (`f_seeds0-4`, `g_pred_seeds0-4`, `g_oracle_seeds0-4`) share the same code, AnchorD, solver,
package versions, device and raw input files, and each has 1,430/1,430 finite results. G(pred) uses the published
`{MASK}` masks; G(ref) uses ClearGrasp's own glass masks. F keeps the sensor readings; G marks them missing inside the mask.

## Mean MAE (cm)

{md(summary)}

\\*Raw sensor is scored only where it gives a reading (38% of glass pixels on D415 test, 72% on D435 test, 60% on D435 val),
so it is not comparable with the full-coverage columns. C fits all valid sensor pixels; D and E use the stated mask.

## Does hiding the sensor's glass readings help? (G minus F)

Positive means G is worse than F.

{md(table(['G(pred) - F', 'G(ref) - F']))}

## Other paired differences

{md(table(['F - C', 'D(pred) - F', 'G(pred) - D(pred)']))}

## By glass size (terciles of the glass fraction)

{md(by_area, '{:.3f}')}

By folder, G(ref) - F: {'; '.join(f"{r.folder} {r.area} {r.G_ref_minus_F_cm:+.2f} cm (n={int(r.Frames)})" for r in by_folder_area.itertuples())}.

## By predicted-mask quality (IoU with the dataset mask)

{md(by_iou)}

## Checks and notes

- {len(empty)} frames have an empty predicted mask ({', '.join(f'{k} {v}' for k, v in empty.folder.value_counts().items())}). Their sensor inputs are identical for G and F; numerical outputs are not exactly equal.
  The largest seed-averaged MAE difference is {cm((empty.Gp - empty.F).abs().max()):.4f} cm. On the other {len(nonempty)} frames G(pred) - F is {ne[0]:+.2f} cm [{ne[1]:+.2f}, {ne[2]:+.2f}].
- Seed range inside a frame (max minus min MAE, averaged over frames): F {cm(t.seed_range_F.mean()):.2f} cm, G(pred) {cm(t.seed_range_Gp.mean()):.2f} cm.
- F and G share the random keys, but their initial scale and bias differ because the sensor pixels they sample differ.
- Intervals resample frames independently. The manifest has no scene grouping, so dependence between related images is unmodelled and intervals may be too narrow.
- ClearGrasp here includes D415 and D435, not L515. This does not replicate the TransCG L515 sensor condition or establish how all sensors with unreliable glass readings behave.
- Reference-mask G does not reverse the subgroup pattern, suggesting imperfect predicted masks are not the sole explanation. This does not establish causal equivalence between mask types.
- D(pred) is worse than F on D435 test (+0.38 cm); its D415-test and D435-val intervals include zero. An interval spanning zero does not establish equivalence.
- Glass-area and IoU groups are post-hoc descriptive comparisons with different image/folder composition. Their associations do not establish a causal size or mask-quality effect; secondary intervals are not multiplicity-adjusted.
- GPU control checks: the per-pixel repeat tolerance was missed on one D435 frame (4.9 mm) while control glass MAE moved by at most
  0.00401 cm; see ANCHORD_CONTROLS.md. These control observations are not an upper bound on every full-run numerical difference.
"""
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="Optional analysis destination; use a new folder to preserve published summaries")
    args = parser.parse_args()
    if args.out:
        OUT = os.path.abspath(args.out)
    main()
