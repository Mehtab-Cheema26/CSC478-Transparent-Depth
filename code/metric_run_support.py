"""Validation and array persistence for separately identified metric smoke runs."""
import json
from pathlib import Path
import numpy as np
import cv2
import anchord_control as ac
from transcg_metric import load_frame

SMOKE_KEYS = {(98, 0, 1), (94, 90, 2), (41, 216, 1), (41, 216, 2)}
CONDITIONS = ("F", "G:gdino_sam2_glass_dilate3", "G:oracle")


def output_path(root, name):
    base = (Path(root) / "results/transcg_metric_v1").resolve()
    target = (base / name).resolve()
    if target == base or not target.is_relative_to(base):
        raise ValueError("Output must be a named child of results/transcg_metric_v1")
    return target


def validate_selection(rows, seeds, conditions):
    frames = [{key: int(row[key]) for key in ("scene", "idx", "cam")} for row in rows]
    if len(frames) != 4 or {tuple(row.values()) for row in frames} != SMOKE_KEYS:
        raise ValueError("Only the four declared smoke frames are allowed")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed not in (0, 1) for seed in seeds):
        raise ValueError("Smoke seeds must be distinct members of {0,1}")
    if len(conditions) != 3 or set(conditions) != set(CONDITIONS):
        raise ValueError("Smoke conditions must be F, frozen predicted G and reference G")
    return frames


def validate_inputs(root, roots, cache_dir, frames, baseline=None):
    root, cache_dir = Path(root), Path(cache_dir)
    if baseline is None:
        baseline = json.loads((root / "results/anchord_pilot_v1/inputs.json").read_text())
    inventory, locations = {}, {}
    for frame in frames:
        key = f"{frame['scene']}_{frame['idx']}_{frame['cam']}"
        folders = [Path(base) / f"scene{frame['scene']}" / str(frame['idx']) for base in roots]
        folder = next((path for path in folders if path.is_dir()), None)
        if folder is None:
            raise FileNotFoundError(str(folders))
        cam = frame["cam"]
        inputs = {}
        for name in (f"depth{cam}.png", f"depth{cam}-gt.png", f"depth{cam}-gt-mask.png"):
            inputs[name] = ac.digest_file(folder / name)
            if inputs[name] != baseline[key][name]:
                raise ValueError(f"Raw input changed: {key}/{name}")
        cache = cache_dir / "DA3MONO-LARGE" / f"{key}_s1.0.npy"
        inputs["da3_cache"] = ac.digest_file(cache)
        if inputs["da3_cache"] != baseline[key]["da3_cache"]:
            raise ValueError(f"Prior changed: {key}")
        prediction = np.load(cache, allow_pickle=False)
        if prediction.shape != (720, 1280) or prediction.dtype != np.float32 or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid full-resolution prior: {key}")
        name = "mask:gdino_sam2_glass_dilate3"
        mask_path = root / "masks/gdino_sam2_glass_dilate3" / (key + ".png")
        inputs[name] = ac.digest_file(mask_path)
        if inputs[name] != baseline[key][name]:
            raise ValueError(f"Frozen mask changed: {key}")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.shape != prediction.shape or mask.ndim != 2 or not np.isin(mask, [0, 255]).all():
            raise ValueError(f"Invalid binary prediction: {key}")
        corrected = load_frame(roots, **frame)
        inputs["rgb_sha256"] = ac.digest_file(folder / f"rgb{cam}.png")
        inputs.update(ac.describe_input("corrected_sensor", corrected["sen"]))
        inputs.update(ac.describe_input("corrected_reference", corrected["gt"]))
        inventory[key] = inputs
        locations[key] = dict(cache=cache, predicted_mask=mask_path)
    return inventory, locations


def keep_npz(path, **arrays):
    """Write a new derived bundle, or require existing arrays to match exactly."""
    path = Path(path)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(saved[name].dtype != np.asarray(value).dtype or
                not np.array_equal(saved[name], value, equal_nan=True) for name, value in arrays.items()):
                raise ValueError(f"Existing derived array differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        # An interrupted write cannot masquerade as a completed ledger entry.
        temporary = path.with_suffix(".npz.part")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    return ac.digest_file(path)
