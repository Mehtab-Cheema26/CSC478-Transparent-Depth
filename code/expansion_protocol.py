"""Frozen experiment identity and pilot-preservation checks for the expansion."""
import hashlib
import json
from pathlib import Path

PILOT_SHA256 = "8687675134654ca5c203c0d8efea350b0d9e343acce75e0567fde66fbb162bcd"
OUTPUT_NAME = "expanded_52_glass_dilate3"
DATA_DIRECTORY = "data_expansion_52/transcg"
MANIFEST_PATH = "manifests/transcg_52.json"
PROTOCOL_PATH = "manifests/transcg_52_protocol.json"
SETTINGS = {
    "prompt": "glass", "dilation_radius": 3, "box_threshold": 0.30, "text_threshold": 0.25,
    "detector": "IDEA-Research/grounding-dino-tiny",
    "segmenter": "facebook/sam2.1-hiera-small", "transformers": "4.57.1",
    "detector_revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    "segmenter_revision": "ee5bba1d82bb8749febdf90f45e84b687142ba03",
}


def json_digest(value):
    """Hash canonical JSON so a Windows checkout's line endings are immaterial."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def read_rows(path):
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Frame list must be a nonempty JSON list")
    keys = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Frame rows must be objects")
        key = tuple(row.get(name) for name in ("scene", "idx", "cam"))
        if any(type(value) is not int for value in key) or key[0] < 1 or key[1] < 0 or key[2] not in (1, 2):
            raise ValueError(f"Invalid frame: {row}")
        keys.append(key)
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate frame keys")
    return rows


def file_digest(path):
    data = path.read_bytes()
    if path.suffix in (".json", ".jsonl", ".csv", ".md", ".txt"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def pilot_snapshot(root):
    paths = [root / "manifest.json"]
    for directory in (root / "masks", root / "results"):
        paths.extend(path for path in directory.rglob("*") if path.is_file())
    return {path.relative_to(root).as_posix(): file_digest(path) for path in sorted(paths)
            if not path.relative_to(root).as_posix().startswith((
                f"masks/{OUTPUT_NAME}/", f"results/predicted_masks/{OUTPUT_NAME}/", "results/expanded_52/"))
            and path.suffix != ".log"}


def verify_pilot(root, snapshot):
    if hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest() != PILOT_SHA256:
        raise ValueError("The original pilot manifest differs from the preserved baseline")
    for relative, expected in snapshot.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or file_digest(path) != expected:
            raise ValueError(f"Protected pilot artifact differs: {relative}")


def load_protocol(root, path):
    protocol = json.loads(Path(path).read_text())
    if protocol.get("schema") != 1 or protocol.get("settings") != SETTINGS:
        raise ValueError("Expansion protocol differs from the agreed frozen settings")
    if protocol.get("output_name") != OUTPUT_NAME or protocol.get("data_directory") != DATA_DIRECTORY:
        raise ValueError("Expansion outputs must use their dedicated directories")
    if protocol.get("manifest_path") != MANIFEST_PATH:
        raise ValueError("Unexpected expanded frame-list path")
    rows = read_rows(root / MANIFEST_PATH)
    if json_digest(rows) != protocol.get("manifest_sha256"):
        raise ValueError("Expanded frame list differs from the frozen protocol")
    scenes = {row["scene"] for row in rows}
    old = set(protocol["pilot_scenes"])
    new = set(protocol["new_scenes"])
    if len(scenes) != 52 or len(old) != 13 or len(new) != 39 or old & new or old | new != scenes:
        raise ValueError("Expected disjoint 13-scene and 39-scene groups covering 52 scenes")
    pilot = read_rows(root / "manifest.json")
    if (old != {row["scene"] for row in pilot} or set(protocol["test_scenes"]) != scenes
            or protocol.get("frames") != len(rows) or protocol.get("viewpoints_per_scene") != 10
            or any(len({row["idx"] for row in rows if row["scene"] == scene}) != 10 for scene in scenes)):
        raise ValueError("Scene coverage differs from the frozen ten-viewpoint design")
    frame_key = lambda row: (row["scene"], row["idx"], row["cam"])
    if not set(map(frame_key, pilot)) <= set(map(frame_key, rows)):
        raise ValueError("Expansion must include every original pilot frame")
    verify_pilot(root, protocol["protected_pilot_files"])
    return protocol, rows


def save_new_json(path, value):
    """Reuse an identical plan and reject changes to an existing frozen plan."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing frozen file differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x", encoding="utf-8") as output:
        output.write(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)
