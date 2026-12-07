"""Strict selection, smoke gating and saved-array review for the corrected L515 pilot."""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import anchord_control as ac
from common import metrics
from metric_run_support import validate_inputs

MANIFEST_SHA256 = "8687675134654ca5c203c0d8efea350b0d9e343acce75e0567fde66fbb162bcd"
MASK_NAMES = ("gdino_sam2_glass_dilate3", "gdino_sam2_glass", "oracle")
CONDITIONS = ("F", *("G:" + name for name in MASK_NAMES))
SEEDS = (0, 1, 2, 3, 4)


def pilot_frames(root):
    path = Path(root) / "manifest.json"
    if ac.digest_file(path) != MANIFEST_SHA256:
        raise ValueError("Original pilot manifest changed")
    rows = json.loads(path.read_text())
    frames = [{k: r[k] for k in ("scene", "idx", "cam")} for r in rows if r["cam"] == 2]
    if (len(rows) != 152 or len(frames) != 76 or len({r["scene"] for r in frames}) != 13 or
            len({tuple(r.values()) for r in frames}) != 76):
        raise ValueError("Expected exactly 76 L515 frames in 13 original scenes")
    return frames


def output_path(root, name):
    base = (Path(root) / "results/transcg_metric_pilot_v1").resolve()
    path = (base / name).resolve()
    if path == base or not path.is_relative_to(base):
        raise ValueError("Output must be a named child of results/transcg_metric_pilot_v1")
    return path


def expected_units(frames):
    return {(r["scene"], r["idx"], r["cam"], s, c) for r in frames for s in SEEDS for c in CONDITIONS}


def read_rows(path):
    """Read without repairing/modifying evidence; incomplete tails are an error here."""
    data = Path(path).read_bytes()
    if data and not data.endswith(b"\n"):
        raise ValueError("Incomplete ledger tail; resume the runner before analysis")
    rows = [json.loads(line) for line in data.decode().splitlines()]
    if len({ac.unit_id(row) for row in rows}) != len(rows):
        raise ValueError("Duplicate pilot units")
    return rows


def validate_pilot_inputs(root, roots, cache_dir, frames):
    inventory, locations = validate_inputs(root, roots, cache_dir, frames)
    baseline = json.loads((Path(root) / "results/anchord_pilot_v1/inputs.json").read_text())
    for key in inventory:
        path = Path(root) / "masks/gdino_sam2_glass" / (key + ".png")
        digest = ac.digest_file(path)
        if digest != baseline[key]["mask:gdino_sam2_glass"]:
            raise ValueError(f"Frozen radius-0 prediction changed: {key}")
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.shape != (720, 1280) or not np.isin(mask, [0, 255]).all():
            raise ValueError(f"Invalid radius-0 binary mask: {key}")
        inventory[key]["mask:gdino_sam2_glass"] = digest
        locations[key]["unexpanded_mask"] = path
    return inventory, locations


def load_smoke_tools(root):
    spec = importlib.util.spec_from_file_location("corrected_smoke_tools", Path(root) / "code/40_check_metric_smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_smoke(root, folder):
    """Recheck recorded evidence, not just its PASS label. Does not perform GPU calls."""
    root, folder = Path(root), Path(folder).resolve()
    report = json.loads((folder / "report.json").read_text())
    if (report.get("kind") != "corrected_metric_smoke_v1" or report.get("passed") is not True or
            report.get("calls") != 72 or len(report.get("checks", [])) != 10 or
            not all(c.get("passed") is True for c in report["checks"]) or
            report.get("tolerances") != dict(pixel_m=ac.PIXEL_TOL_M, mae_m=ac.MAE_TOL_M, init=ac.INIT_TOL)):
        raise ValueError("A complete passing 72-call smoke is required")
    tools = load_smoke_tools(root)
    if report["controller_sha256"] != ac.digest_file(root / "code/40_check_metric_smoke.py"):
        raise ValueError("Smoke controller changed")
    identity = report["identity"]
    for name, digest in identity["code_sha256"].items():
        if ac.digest_file(root / "code" / name) != digest:
            raise ValueError(f"Source differs from passing smoke: {name}")
    if ac.digest_file(root / "controls/transcg_metric_v1/PROTOCOL.md") != identity["protocol_sha256"]:
        raise ValueError("Smoke protocol changed")
    frames = tools.validate_selection(json.loads((root / "controls/pilot_masks/smoke_frames.json").read_text()),
                                      [0, 1], tools.CONDITIONS)
    expected = {(r["scene"], r["idx"], r["cam"], s, c) for r in frames for s in (0, 1) for c in tools.CONDITIONS}
    passes = {}
    for name in ("reference", "reversed", "resumed"):
        path = folder / name
        rows = {ac.unit_id(r): r for r in read_rows(path / "rows.jsonl")}
        if set(rows) != expected or json.loads((path / "identity.json").read_text()) != identity:
            raise ValueError("Smoke unit coverage or identity changed")
        tools.check_saved_metrics(path, rows)
        passes[name] = rows
    for name in ("reversed", "resumed"):
        if not all(c["passed"] for c in tools.compare_passes(folder / "reference", folder / name)):
            raise ValueError("Smoke repeated/order/resume comparison failed")
    for unit, row in passes["reference"].items():
        if unit[-1] == "G:gdino_sam2_glass_dilate3" and row["mask_pixels"] == 0:
            f = passes["reference"][unit[:-1] + ("F",)]
            if ac.input_differences(f, row) or not ac.results_match(
                    f, row, tools.saved_depth(folder / "reference", f), tools.saved_depth(folder / "reference", row))["passed"]:
                raise ValueError("Smoke empty-mask equivalence failed")
    starts = read_json_lines(folder / "resumed/runlog.jsonl")
    if len(starts) != 2 or starts[1]["already_done"] != 7 or starts[1]["to_do"] != 17:
        raise ValueError("Smoke resume evidence changed")
    hashes = {name + "/" + filename: ac.digest_file(folder / name / filename)
              for name in passes for filename in ("rows.jsonl", "identity.json", "inputs.json", "runlog.jsonl")}
    return dict(report_sha256=ac.digest_file(folder / "report.json"), evidence_sha256=hashes, identity=identity)


def read_json_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def relative_file(folder, name):
    path = (Path(folder) / name).resolve()
    if not path.is_relative_to(Path(folder).resolve()):
        raise ValueError("Saved evidence path escapes run")
    return path


def verify_row(folder, row):
    """Recompute accuracy and exact actual inputs from retained arrays."""
    for field in ("depth_file", "input_bundle"):
        if ac.digest_file(relative_file(folder, row[field])) != row[field + "_sha256"]:
            raise ValueError("Saved output/input checksum changed")
    depth = read_depth(relative_file(folder, row["depth_file"]))
    with np.load(relative_file(folder, row["input_bundle"]), allow_pickle=False) as data:
        reference, mask = data["reference_m"], data["reference_mask"]
        if depth.shape != reference.shape or depth.shape != (720, 1280):
            raise ValueError("Wrong prediction shape")
        target = mask & (reference > 0)
        scores = metrics(depth, reference, target)
        if scores is None or scores["n"] != int(target.sum()) or row["cov"] != 1.0:
            raise ValueError("Incomplete AnchorD scored support")
        if any(not np.isfinite(v) or not np.isclose(v, row[k], rtol=1e-10, atol=1e-12) for k, v in scores.items()):
            raise ValueError("Saved output does not reproduce recorded metrics")
        _, name = ac.parse_condition(row["condition"])
        mask = None if name is None else data["reference_mask"] if name == "oracle" else data[
            "predicted_mask" if name == MASK_NAMES[0] else "unexpanded_mask"]
        sensor = ac.sensor_input(data["sensor_m"], mask)
        actual = dict(**ac.describe_input("sensor", sensor), **ac.describe_input("mde", data["relative_prior"]))
        if ac.input_differences(row, actual) or row["mask_pixels"] != (0 if mask is None else int(mask.sum())):
            raise ValueError("Recorded actual solver inputs differ from saved corrected inputs")
    return depth


def validate_unit_set(rows, frames, complete=True):
    got = [ac.unit_id(row) for row in rows]
    expected = expected_units(frames)
    if len(set(got)) != len(got) or not set(got) <= expected or (complete and set(got) != expected):
        raise ValueError("Pilot requires the exact fixed frame/seed/condition set")


def depth_payload(depth):
    """Byte shuffle before ZIP compression; every original float bit is retained."""
    depth = np.ascontiguousarray(depth)
    if depth.shape != (720, 1280) or depth.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("Expected full-resolution float32/64 solver output")
    return dict(depth_byte_planes=depth.view(np.uint8).reshape(-1, depth.dtype.itemsize).T.copy(),
                depth_shape=np.asarray(depth.shape, np.int64),
                depth_dtype=np.frombuffer(depth.dtype.str.encode("ascii"), dtype=np.uint8).copy())


def read_depth(path):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"depth_byte_planes", "depth_shape", "depth_dtype"}:
            raise ValueError("Unexpected depth payload")
        shape = tuple(data["depth_shape"].tolist())
        encoded = data["depth_dtype"]
        if encoded.dtype != np.uint8 or encoded.ndim != 1 or encoded.size > 4:
            raise ValueError("Invalid dtype encoding")
        dtype = np.dtype(encoded.tobytes().decode("ascii"))
        planes = data["depth_byte_planes"]
        if (shape != (720, 1280) or dtype not in (np.dtype("float32"), np.dtype("float64")) or
                planes.dtype != np.uint8 or planes.shape != (dtype.itemsize, 720 * 1280)):
            raise ValueError("Invalid byte-shuffled depth array")
        return planes.T.copy().reshape(-1).view(dtype).reshape(shape)
