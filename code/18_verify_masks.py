"""Verify preserved mask artifacts and pilot control cases using CPU only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from expansion_protocol import PILOT_SHA256, PROTOCOL_PATH, json_digest, load_protocol

ROOT = Path(__file__).resolve().parent.parent


def digest(path, algorithm):
    if algorithm == "canonical-json-sha256":
        return json_digest(json.loads(path.read_text()))
    data = path.read_bytes()
    if algorithm == "normalized-text-sha256":
        data = data.replace(b"\r\n", b"\n")
    elif algorithm != "sha256":
        raise ValueError(f"Unknown fingerprint algorithm: {algorithm}")
    return hashlib.sha256(data).hexdigest()


def checked_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or unexpected mask-control file: {relative}")
    return path


def verify(root):
    import cv2
    import numpy as np

    protocol, _ = load_protocol(root, root / PROTOCOL_PATH)
    folder = root / "controls/pilot_masks"
    receipt = json.loads((folder / "receipt.json").read_text())
    if (receipt["original_pilot_manifest_sha256"] != PILOT_SHA256
            or receipt["experiment_settings"] != protocol["settings"]
            or receipt["experiment_protocol_sha256"] != json_digest(protocol)):
        raise ValueError("Mask controls differ from the frozen experiment")
    for relative, info in receipt["artifacts"].items():
        path = checked_path(folder, relative)
        if digest(path, info["algorithm"]) != info["sha256"]:
            raise ValueError(f"Control artifact differs: {relative}")
    preservation = json.loads((folder / "mask_preservation.json").read_text())
    for relative, info in preservation["files"].items():
        path = checked_path(root, relative)
        if digest(path, info["algorithm"]) != info["sha256"]:
            raise ValueError(f"Preserved artifact differs: {relative}")
    expected_pngs = {name for name in preservation["files"] if name.endswith(".png")}
    protected_folders = {str(Path(name).parent) for name in expected_pngs}
    observed_pngs = {path.relative_to(root).as_posix() for directory in protected_folders
                     for path in (root / directory).glob("*.png")}
    if expected_pngs != observed_pngs or len(expected_pngs) != preservation["mask_pngs"] or len(expected_pngs) != 1948:
        raise ValueError("Saved mask coverage differs from the preserved 1,948 PNGs")
    pilot = json.loads((root / "manifest.json").read_text())
    key = lambda row: tuple(int(row[name]) for name in ("scene", "idx", "cam"))
    pilot_positions = {key(row): number for number, row in enumerate(pilot, 1)}
    with (folder / "empty_cases.csv").open(newline="") as source:
        cases = list(csv.DictReader(source))
    expected_empty = {key(row) for row in json.loads((folder / "empty_frames.json").read_text())}
    if len(cases) != 14 or len(expected_empty) != 14 or {key(row) for row in cases} != expected_empty:
        raise ValueError("Wrong empty-mask case coverage")
    counts = {"D435": 0, "L515": 0}
    for row in cases:
        frame = key(row)
        if frame not in pilot_positions or int(row["pilot_manifest_position"]) != pilot_positions[frame]:
            raise ValueError(f"Control frame differs from the pilot: {frame}")
        camera = {1: "D435", 2: "L515"}[frame[2]]
        if row["camera"] != camera or int(row["reference_pixels"]) <= 0:
            raise ValueError(f"Invalid camera or reference region: {frame}")
        counts[camera] += 1
        for column in ("primary_mask", "undilated_mask"):
            path = checked_path(root, row[column])
            if digest(path, "sha256") != row[column + "_sha256"]:
                raise ValueError(f"Control PNG differs: {path}")
            mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if mask is None or mask.shape != (720, 1280) or mask.dtype != np.uint8 or np.count_nonzero(mask):
                raise ValueError(f"Expected an empty full-resolution binary mask: {path}")
    if counts != receipt["empty_by_camera"]:
        raise ValueError("Camera counts differ")
    smoke = json.loads((folder / "smoke_frames.json").read_text())
    if len(smoke) != 4 or len({key(row) for row in smoke}) != 4:
        raise ValueError("Wrong smoke-control coverage")
    for row in smoke:
        frame = key(row)
        if frame not in pilot_positions or row["case"] not in ("empty", "nonempty"):
            raise ValueError("Smoke cases must come from the existing pilot")
        path = root / "masks/gdino_sam2_glass_dilate3" / f"{frame[0]}_{frame[1]}_{frame[2]}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if (np.count_nonzero(mask) == 0) != (row["case"] == "empty"):
            raise ValueError("Wrong smoke-case type")
    print(f"PASS: {len(expected_pngs)} mask PNGs and frozen manifests/configurations unchanged")
    print(f"PASS: 14 empty pilot cases (D435={counts['D435']}, L515={counts['L515']})")
    print("PASS: four pilot smoke cases; no model loading or depth inference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    verify(args.root.resolve())
