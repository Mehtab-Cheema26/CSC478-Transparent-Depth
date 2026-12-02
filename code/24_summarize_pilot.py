"""Supplementary saved-pilot metrics and figures; CPU only, no new inference.

This descriptive analysis was added after the primary pilot. The primary endpoints
remain those in controls/anchord_pilot_v1/PROTOCOL.md. Existing output is not replaced.
"""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stats import scene_bootstrap

ROOT = Path(__file__).resolve().parent.parent
FRAME = ["scene", "idx", "cam"]
METRICS = ["mae", "rmse", "rel", "d105", "d110", "d125", "cov"]
PRIMARY = "G:gdino_sam2_glass_dilate3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/pilot_supplement")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Use a new output directory: {args.out}")
    run = ROOT / "results/anchord_pilot_v1"
    identity = json.loads((run / "identity.json").read_text())
    df = pd.read_json(run / "rows.jsonl", lines=True)
    importlib.import_module("21_analyze_anchord_pilot").check_complete(df, identity)
    if not np.isfinite(df[METRICS].to_numpy()).all():
        raise ValueError("Nonfinite supplementary metric")
    args.out.mkdir(parents=True)
    frame_means = df.groupby(FRAME + ["condition"])[METRICS].mean().reset_index()
    metrics = frame_means.groupby(["cam", "condition"])[METRICS].mean().reset_index()
    metrics["camera"] = metrics.cam.map({1: "D435", 2: "L515"})
    metrics.to_csv(args.out / "all_metrics.csv", index=False)
    runtime = df.groupby(["cam", "condition"]).seconds.agg(["count", "mean", "median", "min", "max"]).reset_index()
    runtime.to_csv(args.out / "call_runtime.csv", index=False)
    # Unique frame reference areas define common, camera-independent tertile cuts.
    oracle = df[df.condition == "G:oracle"].groupby(FRAME).mask_pixels.first()
    areas = (oracle / (720 * 1280)).rename("reference_fraction").reset_index()
    areas["area_group"], cuts = pd.qcut(areas.reference_fraction, 3, labels=["small", "medium", "large"], retbins=True)
    pivot = df.pivot(index=FRAME + ["seed"], columns="condition", values="mae")
    paired = ((pivot[PRIMARY] - pivot.F) * 100).rename("difference_cm").reset_index().merge(areas, on=FRAME, validate="many_to_one")
    grouped = []
    for (cam, group), part in paired.groupby(["cam", "area_group"], observed=True):
        by_frame = part.groupby(FRAME).difference_cm.mean()
        mean, low, high, scenes = scene_bootstrap(by_frame, by_frame.index.get_level_values("scene"))
        grouped.append(dict(camera={1: "D435", 2: "L515"}[cam], area_group=str(group), frames=len(by_frame), scenes=scenes,
                            mean_difference_cm=mean, ci_low=low, ci_high=high,
                            interpretation="Post-hoc descriptive subgroup; pointwise intervals, no multiplicity correction"))
    pd.DataFrame(grouped).to_csv(args.out / "mask_area_contrasts.csv", index=False)
    areas.to_csv(args.out / "frame_reference_areas.csv", index=False)
    plt.rcParams.update({"font.family": "Arial", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=False)
    labels = ["F", "G radius 3", "G radius 0", "G reference"]
    conditions = ["F", PRIMARY, "G:gdino_sam2_glass", "G:oracle"]
    for cam, axis in zip((1, 2), axes):
        values = metrics[metrics.cam == cam].set_index("condition").loc[conditions, "mae"] * 100
        axis.bar(labels, values, color=["#8C9AA8", "#245A81", "#347D77", "#C28644"])
        for index, value in enumerate(values):
            axis.text(index, value + .03 * max(values), f"{value:.2f}", ha="center")
        axis.set(title={1: "D435", 2: "L515"}[cam], ylabel="Glass MAE (cm); lower is better", ylim=(0, max(values) * 1.22))
        axis.tick_params(axis="x", labelsize=9)
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out / "controlled_camera_mae.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for cam, axis in zip((1, 2), axes):
        sub = df[df.cam == cam]
        values = sub.pivot(index=FRAME + ["seed"], columns="condition", values="mae")
        values = ((values[PRIMARY] - values.F) * 100).groupby("seed").mean()
        axis.plot(values.index, values, "o-", color="#245A81")
        axis.axhline(0, color="#8C9AA8", linestyle="--")
        axis.set(title={1: "D435", 2: "L515"}[cam], xlabel="Fixed repeat seed", ylabel="Mean G radius 3 minus F (cm)", xticks=range(5))
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out / "primary_seed_differences.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    meta = dict(source="results/anchord_pilot_v1/rows.jsonl", analysis="Post-hoc descriptive supplementary analysis",
                reference_area_tertile_cuts=cuts.tolist(), frames=152, seeds=identity["seeds"],
                runtime_scope="AnchorD calls only; includes first-call overhead; excludes mask/DA3 inference, loading and acquisition",
                primary_protocol_unchanged=True)
    (args.out / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    lines = ["# Controlled pilot supplementary summaries", "", "Added December 1, 2026 from the completed pilot; no new inference.", "",
             "The frozen primary comparison remains radius-3 G minus F, separately by camera. These extra metrics and mask-area groups are descriptive.", "",
             "`all_metrics.csv` averages seeds within frames, then gives every frame equal weight. MAE and RMSE are in metres; REL is unitless; delta and coverage values are fractions.", "",
             "`mask_area_contrasts.csv` reports primary paired differences in cm within reference-area tertiles computed from 152 unique frames. Whole-scene intervals within these post-hoc groups are pointwise and uncorrected for multiple comparisons.", "",
             "`call_runtime.csv` describes saved AnchorD call durations, including the first call. It does not measure end-to-end system latency.", "",
             "![Controlled camera results](controlled_camera_mae.png)", "", "![Primary differences by seed](primary_seed_differences.png)", ""]
    (args.out / "README.md").write_text("\n".join(lines))
    print(args.out)


if __name__ == "__main__":
    main()
