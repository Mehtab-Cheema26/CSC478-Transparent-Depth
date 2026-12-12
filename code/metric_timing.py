"""Pure validation helpers for the camera-corrected timing diagnostic."""
import json
from pathlib import Path
import re
import numpy as np
import anchord_control as ac
from transcg_metric import DEPTH_UNITS_PER_METRE, decode_depth

STAGES = ("read_s", "mask_s", "da3_s", "grounding_s", "pipeline_s")
KEYS = ((98,0,1),(94,90,2),(41,216,1),(41,216,2))
FLAGS = "--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"


def frames(root):
    rows = json.loads((Path(root)/"controls/pilot_masks/smoke_frames.json").read_text())
    selected = [{k:int(row[k]) for k in ("scene","idx","cam")} for row in rows]
    if [tuple(row.values()) for row in selected] != list(KEYS):
        raise ValueError("Fixed timing frames or order changed")
    return selected


def output_path(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}",name):
        raise ValueError("Use a safe single timing run name")
    return Path(root)/"results/pipeline_timing_metric_v1"/name


def sensor_fingerprint(raw, camera):
    sensor = decode_depth(raw,camera)
    return sensor, dict(depth_divisor=DEPTH_UNITS_PER_METRE[camera],
                        **ac.describe_input("corrected_sensor",sensor))


def summarize(rows):
    return {name:dict(mean=float(np.mean([r[name] for r in rows])),
                      median=float(np.median([r[name] for r in rows])),
                      minimum=float(min(r[name] for r in rows)),maximum=float(max(r[name] for r in rows)))
            for name in STAGES}


def validate_rows(rows, selected, grounding):
    expected = {(r["scene"],r["idx"],r["cam"],repeat) for r in selected for repeat in range(3)}
    got = [(int(r["scene"]),int(r["idx"]),int(r["cam"]),int(r["repeat"])) for r in rows]
    if len(rows)!=12 or len(set(got))!=12 or set(got)!=expected:
        raise ValueError("Expected all four frames in each of three repetitions")
    for row in rows:
        values = [row[name] for name in STAGES]
        if (row["grounding"]!=grounding or not np.isfinite(values).all() or min(values)<0 or
                row["pipeline_s"]+1e-6 < sum(row[name] for name in STAGES[:-1])):
            raise ValueError("Invalid stage timing or grounding variant")
        if row["changed_mask_pixels"]!=0 or not row["prior_matches_original"]:
            raise ValueError("Fresh masks/priors did not reproduce frozen inputs")
        if row["depth_divisor"]!=DEPTH_UNITS_PER_METRE[int(row["cam"])]:
            raise ValueError("Wrong camera-specific physical decoding")
        if not 0 < row["output_finite_positive_pixels"] <=720*1280:
            raise ValueError("Invalid grounded output support; preserve it for review")


def canonical_sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
