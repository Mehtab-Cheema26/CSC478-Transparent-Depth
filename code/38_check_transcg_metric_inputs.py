"""Verify corrected-unit smoke inputs and released calibration without GPU inference.

Usage: python code/38_check_transcg_metric_inputs.py --data-root DIR --cache-dir DIR [--out NEW_JSON]
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from transcg_metric import DEPTH_UNITS_PER_METRE, load_frame

ROOT = Path(__file__).resolve().parent.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, nargs="+", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError("Use a new receipt path")
    baseline = json.loads((ROOT / "results/anchord_pilot_v1/inputs.json").read_text())
    release = json.loads((ROOT / "calibration/transcg/release_inspection.json").read_text())
    calibration = {}
    for item in release:
        if item["member"].endswith(".npy"):
            name = Path(item["member"]).name
            path = ROOT / "calibration/transcg" / name
            if sha(path) != item["sha256"]:
                raise ValueError("Released calibration bytes changed")
            matrix = np.load(path, allow_pickle=False)
            if matrix.shape != (3,3) or not np.isfinite(matrix).all():
                raise ValueError("Invalid camera calibration")
            calibration[int(name[0])] = dict(file=name, sha256=item["sha256"], matrix=matrix.tolist())
    rows = json.loads((ROOT / "controls/pilot_masks/smoke_frames.json").read_text())
    checked = []
    for row in rows:
        frame = {name: int(row[name]) for name in ("scene", "idx", "cam")}
        key = f"{frame['scene']}_{frame['idx']}_{frame['cam']}"
        directories = [root / f"scene{frame['scene']}" / str(frame['idx']) for root in args.data_root]
        directory = next((p for p in directories if p.is_dir()), None)
        if directory is None:
            raise FileNotFoundError(str(directories))
        cam = frame["cam"]
        inputs = {}
        for name in (f"depth{cam}.png", f"depth{cam}-gt.png", f"depth{cam}-gt-mask.png"):
            inputs[name] = sha(directory / name)
            if inputs[name] != baseline[key][name]:
                raise ValueError(f"Historical raw input changed: {key}/{name}")
        cache = args.cache_dir / "DA3MONO-LARGE" / f"{key}_s1.0.npy"
        inputs["da3_cache"] = sha(cache)
        if inputs["da3_cache"] != baseline[key]["da3_cache"]:
            raise ValueError(f"Historical prior changed: {key}")
        mask_path = ROOT / "masks/gdino_sam2_glass_dilate3" / (key + ".png")
        inputs["mask:gdino_sam2_glass_dilate3"] = sha(mask_path)
        if inputs["mask:gdino_sam2_glass_dilate3"] != baseline[key]["mask:gdino_sam2_glass_dilate3"]:
            raise ValueError(f"Predicted mask changed: {key}")
        converted = load_frame(args.data_root, **frame)
        inputs["rgb_sha256"] = sha(directory / f"rgb{cam}.png")
        selected = converted["mask"] & (converted["gt"] > 0)
        result = dict(frame_key=key, camera={1:"D435",2:"L515"}[cam],
                      depth_units_per_metre=DEPTH_UNITS_PER_METRE[cam],
                      shape=list(converted["gt"].shape), reference_glass_pixels=int(selected.sum()),
                      reference_glass_median_m=float(np.median(converted["gt"][selected])),
                      source_hashes=inputs, calibration=calibration[cam])
        checked.append(result)
        print(f"{key}: divisor={result['depth_units_per_metre']:g}, reference glass median={result['reference_glass_median_m']:.4f} m", flush=True)
    receipt = dict(status="PASS", purpose="Corrected-unit input preflight only; no model loading or inference",
                   corrected_results_exist=False, frames=checked,
                   source_sha256={name:sha(ROOT / "code" / name) for name in ("transcg_metric.py", Path(__file__).name)})
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(receipt, out, indent=2)
            out.write("\n")
    print("PASS: four fixed inputs, unchanged priors/masks, released intrinsics and corrected decoding; no GPU run started")


if __name__ == "__main__":
    main()
