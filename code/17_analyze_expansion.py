"""Summarize empty masks and exploratory paired camera contrasts without inference."""
import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd
from expansion_protocol import OUTPUT_NAME, PROTOCOL_PATH, json_digest, load_protocol, verify_pilot
from stats import scene_bootstrap

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("summary", Path(__file__).with_name("14_summarize_expansion.py"))
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def analyze(root, protocol, frames):
    destination = root / "results/expanded_52"
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for cohort, scenes in (("new_39", protocol["new_scenes"]), ("pilot_scenes_13", protocol["pilot_scenes"]), ("all_52", protocol["test_scenes"])):
        subset = frames[frames.scene.isin(scenes)]
        for camera in ("D435", "L515", "overall"):
            group = subset if camera == "overall" else subset[subset.camera == camera]
            nonempty = group[group.predicted_pixels > 0]
            records.append(dict(cohort=cohort, camera=camera, frames=len(group), empty=int((group.predicted_pixels == 0).sum()),
                                nonempty_zero_overlap=int(((group.predicted_pixels > 0) & (group.iou == 0)).sum()),
                                iou_below_025=int((group.iou < .25).sum()), nonempty_frames=len(nonempty),
                                nonempty_iou=nonempty.iou.mean(), nonempty_precision=nonempty.precision.mean(),
                                nonempty_recall=nonempty.recall.mean()))
    failures = pd.DataFrame(records)
    failures.to_csv(destination / "failure_counts.csv", index=False)
    scene = frames.groupby(["scene", "camera"])[["iou", "precision", "recall"]].mean().reset_index()
    scene["cohort"] = scene.scene.map(lambda value: "new_39" if value in protocol["new_scenes"] else "pilot_scenes_13")
    scene.to_csv(destination / "per_scene.csv", index=False)
    paired_rows = []
    for cohort, scenes in (("new_39", protocol["new_scenes"]), ("all_52", protocol["test_scenes"])):
        group = frames[frames.scene.isin(scenes)]
        for metric in ("iou", "precision", "recall"):
            pivot = group.pivot(index=["scene", "idx"], columns="cam", values=metric).dropna()
            difference = pivot[1] - pivot[2]
            mean, low, high, k = scene_bootstrap(difference, difference.index.get_level_values("scene"))
            paired_rows.append(dict(cohort=cohort, contrast="D435_minus_L515", metric=metric, paired_views=len(pivot),
                                    scenes=k, mean=mean, ci_low=low, ci_high=high, status="exploratory"))
    pd.DataFrame(paired_rows).to_csv(destination / "paired_camera_differences.csv", index=False)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    protocol, rows = load_protocol(root, root / PROTOCOL_PATH)
    source = root / "results/predicted_masks" / OUTPUT_NAME
    config = json.loads((source / "config.json").read_text())
    if (config.get("protocol_sha256") != json_digest(protocol) or config.get("frames") != len(rows)
            or any(config.get(key) != value for key, value in protocol["settings"].items())):
        raise ValueError("Scores differ from the full frozen protocol")
    frames = pd.read_csv(source / "per_frame.csv")
    summary.validate_table(frames, rows)
    print(analyze(root, protocol, frames).to_string(index=False))
    verify_pilot(root, protocol["protected_pilot_files"])


if __name__ == "__main__":
    main()
