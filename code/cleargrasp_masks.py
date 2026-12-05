"""Frozen ClearGrasp segmentation helpers; inference is reused from 11_predict_masks.py."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_NAME = "cleargrasp_glass_dilate3"
FOLDERS = {("real-test", "d415"), ("real-test", "d435"), ("real-val", "d435")}


def sha256(path):
    result = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def settings(root=ROOT):
    value = json.loads((root / "manifests/transcg_52_protocol.json").read_text())["settings"]
    expected = dict(prompt="glass", dilation_radius=3, box_threshold=0.30, text_threshold=0.25,
                    detector="IDEA-Research/grounding-dino-tiny", segmenter="facebook/sam2.1-hiera-small",
                    transformers="4.57.1", detector_revision="a2bb814dd30d776dcf7e30523b00659f4f141c71",
                    segmenter_revision="ee5bba1d82bb8749febdf90f45e84b687142ba03")
    if value != expected:
        raise ValueError("TransCG settings differ from the agreed frozen ClearGrasp settings")
    return value


def read_manifest(path):
    import cleargrasp_data as cg
    manifest = json.loads(Path(path).read_text())
    rows = manifest["frames"]
    keys = [cg.frame_key(row) for row in rows]
    if manifest.get("n_frames") != 286 or len(rows) != 286 or len(set(keys)) != len(rows):
        raise ValueError("Expected the frozen 286 unique ClearGrasp frames")
    if {(row["split"], row["camera"]) for row in rows} != FOLDERS:
        raise ValueError("Unexpected ClearGrasp split/camera coverage")
    if any(not re.fullmatch(r"\d{9}", row["id"]) for row in rows):
        raise ValueError("Unsafe or noncanonical frame ID")
    return rows


def verify_inputs(data_root, rows):
    import cleargrasp_data as cg
    from PIL import Image
    inventory = {}
    for number, row in enumerate(rows, 1):
        key = cg.frame_key(row)
        inventory[key] = {}
        for kind in cg.FILES:
            path = Path(cg.file_path(str(data_root), row, kind))
            if not path.is_file() or sha256(path) != row["sha256"][kind]:
                raise ValueError(f"Missing or changed {kind}: {path}")
            inventory[key][kind] = row["sha256"][kind]
        with Image.open(cg.file_path(str(data_root), row, "rgb")) as image:
            width, height = image.size
        with Image.open(cg.file_path(str(data_root), row, "mask")) as mask:
            if mask.size != (width, height):
                raise ValueError(f"RGB/reference mask size mismatch: {key}")
        inventory[key]["shape"] = [height, width]
        if number % 25 == 0 or number == len(rows):
            print(f"[{number}/{len(rows)}] input hashes and dimensions verified", flush=True)
    return inventory


def dilate(mask, radius=3):
    import cv2
    import numpy as np
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0 if radius else mask.astype(bool)


def load_prediction(path, shape):
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "L":
            raise ValueError(f"Expected an 8-bit single-channel PNG: {path}")
        array = np.asarray(image)
    if array.shape != tuple(shape) or not np.isin(array, [0, 255]).all():
        raise ValueError(f"Wrong prediction dimensions or nonbinary values: {path}")
    return array > 0


def save_prediction(path, mask):
    import numpy as np
    from PIL import Image
    path = Path(path)
    temporary = path.with_suffix(".tmp.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(temporary)
    temporary.replace(path)


def summarize(records):
    """Per-frame means; keep real-val separate from real-test."""
    groups = {}
    for record in records:
        groups.setdefault((record["split"], record["camera"]), []).append(record)
    groups[("all", "all")] = records
    result = []
    for (split, camera), rows in sorted(groups.items()):
        result.append(dict(split=split, camera=camera, frames=len(rows),
                           empty=sum(r["predicted_pixels"] == 0 for r in rows),
                           **{name: sum(r[name] for r in rows) / len(rows)
                              for name in ("iou", "precision", "recall")}))
    return result
