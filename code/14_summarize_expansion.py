"""Report mask quality for the 39 new scenes and all 52, with scene-bootstrap intervals."""
import argparse
import json
from pathlib import Path

from expansion_protocol import OUTPUT_NAME, PROTOCOL_PATH, json_digest, load_protocol, verify_pilot

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["scene", "idx", "cam"]
METRICS = ["iou", "precision", "recall"]


def validate_table(table, rows):
    import numpy as np
    import pandas as pd

    required = KEYS + METRICS + ["camera", "predicted_pixels", "gt_pixels"]
    if set(required) - set(table.columns):
        raise ValueError("Per-frame scores lack required columns")
    expected = pd.DataFrame(rows)[KEYS]
    if (len(table) != len(expected) or table.duplicated(KEYS).any()
            or set(map(tuple, table[KEYS].to_numpy())) != set(map(tuple, expected.to_numpy()))):
        raise ValueError("Scores must cover every frozen frame exactly once")
    values = table[METRICS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Invalid mask quality values")
    if not (table.camera == table.cam.map({1: "D435", 2: "L515"})).all():
        raise ValueError("Camera labels differ from camera IDs")
    pixels = table[["predicted_pixels", "gt_pixels"]].to_numpy(dtype=float)
    if not np.isfinite(pixels).all() or (pixels < 0).any() or (pixels > 1280 * 720).any() or (pixels % 1).any():
        raise ValueError("Invalid foreground pixel counts")


def summarize(table, protocol, n_boot=10000):
    from stats import scene_bootstrap

    records = []
    for cohort, scenes in (("new_39", protocol["new_scenes"]), ("all_52", protocol["test_scenes"])):
        subset = table[table.scene.isin(scenes)]
        for camera in ("D435", "L515", "overall"):
            selected = subset if camera == "overall" else subset[subset.camera == camera]
            if set(selected.scene) != set(scenes):
                raise ValueError(f"Incomplete scene coverage in {cohort}/{camera}")
            record = dict(cohort=cohort, camera=camera, frames=len(selected),
                          scenes=selected.scene.nunique(), empty_predictions=int((selected.predicted_pixels == 0).sum()))
            for metric in METRICS:
                mean, low, high, _ = scene_bootstrap(selected[metric], selected.scene, n_boot=n_boot, seed=0)
                record.update({metric: mean, f"{metric}_ci_low": low, f"{metric}_ci_high": high})
            records.append(record)
    return records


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
        raise ValueError("Scores were not generated with the full frozen expansion protocol")
    import pandas as pd
    table = pd.read_csv(source / "per_frame.csv")
    validate_table(table, rows)
    results = pd.DataFrame(summarize(table, protocol))
    destination = root / "results/expanded_52"
    destination.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination / "mask_quality.csv", index=False)
    lines = ["# Frozen 52-scene mask evaluation", "",
             f"Protocol SHA-256 `{json_digest(protocol)}`.", "",
             "Means are per-frame averages. Intervals use 10,000 whole-scene bootstrap replicates, seed 0.", "",
             "The 39-scene cohort excludes every pilot scene. The all-52 result includes the 13 scenes used in prompt selection.", "",
             "| Cohort | Camera | Frames | Scenes | IoU, 95% CI | Precision, 95% CI | Recall, 95% CI | Empty |",
             "|---|---|---:|---:|---|---|---|---:|"]
    for record in results.to_dict("records"):
        cells = [f"{100 * record[metric]:.2f}% [{100 * record[metric + '_ci_low']:.2f}, {100 * record[metric + '_ci_high']:.2f}]"
                 for metric in METRICS]
        lines.append(f"| {record['cohort']} | {record['camera']} | {record['frames']} | {record['scenes']} | "
                     + " | ".join(cells) + f" | {record['empty_predictions']} |")
    lines.extend(["", "Reference masks are the released files, including attached fixtures. Their optical transparency remains unresolved.",
                  "", "These are segmentation results. New depth runs remain on hold pending agreement on the pilot comparisons.", ""])
    (destination / "MASK_QUALITY.md").write_text("\n".join(lines), encoding="utf-8")
    verify_pilot(root, protocol["protected_pilot_files"])
    print(results[["cohort", "camera", "frames", "scenes", *METRICS]].to_string(index=False))
    print(f"Saved {destination / 'MASK_QUALITY.md'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
