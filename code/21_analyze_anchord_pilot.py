"""Analysis of a complete controlled AnchorD run. Cameras are never pooled.
Usage: python 21_analyze_anchord_pilot.py --run ../results/anchord_controlled/NAME
       [--d-results MASKNAME=all_MASKNAME.csv ...]     # deterministic method D from 05_run_all_da3.py
Seeds are repeats of the same frames: each frame is averaged over seeds BEFORE the scene-cluster bootstrap, so
adding seeds does not add scenes. The interval covers scene sampling, with seed variation reported separately."""
import argparse, json, os
import numpy as np, pandas as pd
import anchord_control as ac
from stats import scene_bootstrap

FRAME = ["scene", "idx", "cam"]
CAMS = {1: "D435", 2: "L515"}
PRIMARY = ("G:gdino_sam2_glass_dilate3", "F")


def check_complete(df, identity):
    """Every frame has exactly one row for every declared seed and condition."""
    seeds, conditions = identity["seeds"], identity["conditions"]
    n_frames = len(df[FRAME].drop_duplicates())
    counts = df.groupby(FRAME + ["seed", "condition"]).size()
    expected = identity["n_frames"] * len(seeds) * len(conditions)
    if (n_frames != identity["n_frames"] or len(df) != expected or len(counts) != expected
            or set(df.seed) != set(seeds) or set(df.condition) != set(conditions)):
        raise SystemExit(f"run is incomplete or inconsistent: {len(df)} rows, expected {expected} "
                         f"({identity['n_frames']} frames x {len(seeds)} seeds x {len(conditions)} conditions). "
                         "Finish it with the same command; partial runs are not analysed.")


def contrasts(conditions):
    """(a, b) pairs reported as a - b, primary comparison first."""
    g = [c for c in conditions if c != "F"]
    pairs = [(c, "F") for c in g] if "F" in conditions else []
    for a, b in (("G:gdino_sam2_glass", PRIMARY[0]), (PRIMARY[0], "G:oracle")):
        if a in conditions and b in conditions:
            pairs.append((a, b))
    return sorted(pairs, key=lambda p: p != PRIMARY)


def summarize(diff):
    """diff: table of per-frame differences in cm, indexed by (scene, idx, cam), one column per seed."""
    per_frame = diff.mean(axis=1)
    scenes = per_frame.index.get_level_values("scene")
    mean, low, high, k = scene_bootstrap(per_frame, scenes)
    by_seed = diff.mean(axis=0)
    by_scene = per_frame.groupby(level="scene").mean()
    several = diff.shape[1] > 1
    return dict(mean=mean, low=low, high=high, scenes=k, scenes_negative=int((by_scene < 0).sum()),
                frames=len(per_frame), frames_negative=int((per_frame < 0).sum()), seeds=diff.shape[1],
                seed_mean_min=by_seed.min(), seed_mean_max=by_seed.max(),
                seed_mean_sd=by_seed.std() if several else np.nan,
                median_frame_sd=diff.std(axis=1).median() if several else np.nan)


def analyze(df, identity, direct):
    """Returns (markdown text, long table of paired frame/seed differences in cm). direct: {mask name: D rows}."""
    check_complete(df, identity)
    lines = ["# Controlled AnchorD analysis", "",
             f"{identity['n_frames']} frames, seeds {identity['seeds']}, scale {identity['scale']}. Values are glass MAE in cm. "
             "Intervals are 95% scene-cluster bootstrap intervals on seed-averaged frame values. Negative differences "
             "favor the first method."]
    paired = []
    for cam, camera in CAMS.items():
        sub = df[df.cam == cam]
        if sub.empty:
            continue
        wide = {c: sub[sub.condition == c].pivot(index=FRAME, columns="seed", values="mae") * 100
                for c in identity["conditions"]}
        lines += ["", f"## {camera}", "", "| Condition | Mean MAE | Lowest seed mean | Highest seed mean | Median frame SD over seeds |",
                  "|---|---:|---:|---:|---:|"]
        for c, t in wide.items():
            sd = t.std(axis=1).median() if t.shape[1] > 1 else np.nan
            lines.append(f"| {c} | {t.values.mean():.3f} | {t.mean().min():.3f} | {t.mean().max():.3f} | {sd:.3f} |")
        comparisons = [(f"{a} - {b}", wide[a] - wide[b]) for a, b in contrasts(identity["conditions"])]
        for name, rows in direct.items():
            d = rows[(rows.method == "D") & (rows.cam == cam)].set_index(FRAME).mae * 100
            for other in ["F", f"G:{name}"]:
                if other not in wide:
                    continue
                if sorted(d.index) != sorted(wide[other].index):
                    raise SystemExit(f"D results for {name} do not cover exactly the {camera} frames of this run")
                aligned = d.loc[wide[other].index]
                # D is deterministic: the same D value is paired with each seed of the other method
                comparisons.append((f"D[{name}] - {other}", wide[other].rsub(aligned, axis=0)))
        lines += ["", "| Comparison | Mean difference [95% interval] | Seed-mean range | Median frame SD over seeds "
                  "| Scenes favoring first | Frames favoring first |", "|---|---|---|---:|---:|---:|"]
        for label, diff in comparisons:
            s = summarize(diff)
            tag = " (primary)" if label == f"{PRIMARY[0]} - {PRIMARY[1]}" else ""
            lines.append(f"| {label}{tag} | {s['mean']:+.3f} [{s['low']:+.3f}, {s['high']:+.3f}] | "
                         f"{s['seed_mean_min']:+.3f} to {s['seed_mean_max']:+.3f} | {s['median_frame_sd']:.3f} | "
                         f"{s['scenes_negative']}/{s['scenes']} | {s['frames_negative']}/{s['frames']} |")
            long = diff.stack().rename("diff_cm").reset_index()
            paired.append(long.assign(camera=camera, comparison=label))
    return "\n".join(lines) + "\n", pd.concat(paired, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--d-results", nargs="*", default=[], metavar="MASKNAME=CSV")
    a = ap.parse_args()
    with open(os.path.join(a.run, "identity.json")) as f:
        identity = json.load(f)
    if identity["uncontrolled"]:
        raise SystemExit("this run left AnchorD's random state uncontrolled; it is a diagnostic, not a result")
    df = pd.DataFrame(ac.read_ledger(os.path.join(a.run, "rows.jsonl")))
    direct = {}
    for item in a.d_results:
        name, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"--d-results expects MASKNAME=CSV, got {item!r}")
        direct[name] = pd.read_csv(os.path.expanduser(path))
    text, paired = analyze(df, identity, direct)
    with open(os.path.join(a.run, "analysis.md"), "w") as f:
        f.write(text)
    paired.to_csv(os.path.join(a.run, "paired.csv"), index=False)
    print(text)


if __name__ == "__main__":
    main()
