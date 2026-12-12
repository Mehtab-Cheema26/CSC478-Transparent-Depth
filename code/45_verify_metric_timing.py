"""Verify corrected timing metadata and the privately transferred source package."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import anchord_control as ac
import cleargrasp_masks as cm
from metric_timing import FLAGS, STAGES, canonical_sha, frames, summarize, validate_rows

ROOT = Path(__file__).resolve().parents[1]


def check_package():
    record = json.loads((ROOT/"METRIC_TIMING_PACKAGE.json").read_text())
    for name,checksum in record["files"].items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or ac.digest_file(path)!=checksum:
            raise ValueError(f"Timing tool missing or modified: {name}")
    for name,checksum in record["shared_sources"].items():
        if canonical_sha(ROOT/name)!=checksum:
            raise ValueError(f"Existing shared source differs: {name}")
    print("PASS: timing package and shared sources verified; no files overwritten or models loaded",flush=True)


def load_rows(path):
    with Path(path).open(newline="",encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        for name in ("scene","idx","cam","repeat","foreground_pixels","changed_mask_pixels","output_finite_positive_pixels"):
            row[name] = int(row[name])
        for name in (*STAGES,"depth_divisor"):
            row[name] = float(row[name])
        if row["prior_matches_original"] not in ("True","False"):
            raise ValueError("Malformed prior agreement flag")
        row["prior_matches_original"] = row["prior_matches_original"]=="True"
    return rows


def verify(folder):
    selected = frames(ROOT)
    identities, summaries = {}, {}
    for variant in ("global","anchord"):
        base = folder/variant
        identity = json.loads((base/"identity.json").read_text())
        summary = json.loads((base/"summary.json").read_text())
        rows = load_rows(base/"per_frame.csv")
        validate_rows(rows,selected,variant)
        if (identity.get("kind")!="camera_corrected_pipeline_timing_v1" or identity["output_units"]!="metres" or
                identity["depth_units_per_metre"]!={"1":1000.,"2":4000.} or identity["settings"]!=cm.settings() or
                identity["xla_flags"]!=FLAGS or identity["seed"]!=0 or
                summary["grounding"]!=variant or summary["frames"]!=4 or summary["repetitions"]!=3 or
                summary["changed_mask_pixels"]!=0):
            raise ValueError("Timing settings or units differ from the protocol")
        if identity["protocol_sha256"]!=ac.digest_file(ROOT/"controls/metric_timing_v1/PROTOCOL.md"):
            raise ValueError("Timing protocol changed")
        for name,checksum in identity["code_sha256"].items():
            if Path(name).name!=name or canonical_sha(ROOT/"code"/name)!=checksum:
                raise ValueError(f"Recorded timing source changed: {name}")
        for row in rows:
            expected = identity["inputs"][row["frame_key"]]
            if (row["prior_payload_sha256"]!=expected["expected_prior_payload_sha256"] or
                    row["corrected_sensor_sha256"]!=expected["corrected_sensor_sha256"]):
                raise ValueError("Timed input fingerprints differ")
        for name,statistics in summarize(rows).items():
            for field,value in statistics.items():
                if not np.isclose(value,summary["stages"][name][field],rtol=1e-10,atol=1e-12):
                    raise ValueError("Timing summary does not reproduce")
        if (not np.isfinite([summary["startup_s"],summary["warmup_s"]]).all() or
                min(summary["startup_s"],summary["warmup_s"])<0 or
                summary["warmup_s"]<identity["warmup"]["pipeline_s"] or
                identity["warmup"]["changed_mask_pixels"] or not identity["warmup"]["prior_matches_original"]):
            raise ValueError("Invalid startup/warmup accounting")
        elapsed = json.loads((base/"elapsed.json").read_text())["script_elapsed_s"]
        if (not np.isfinite(elapsed) or elapsed+1e-6 < summary["startup_s"]+summary["warmup_s"]+
                sum(r["pipeline_s"] for r in rows)):
            raise ValueError("Stage accounting exceeds recorded script elapsed time")
        identities[variant],summaries[variant] = identity,summary
    for name in ("inputs","settings","anchord","da3","driver","depth_units_per_metre","protocol_sha256","code_sha256"):
        if identities["global"][name]!=identities["anchord"][name]:
            raise ValueError(f"Grounding variants used different {name}")
    report = dict(passed=True,kind="camera_corrected_timing_review_v1",measured_rows=24,warmups=2,
                  scope="Four diagnostic frames, three repetitions per grounder; not representative throughput",
                  summaries=summaries,files={str(p.relative_to(folder)):ac.digest_file(p)
                    for p in sorted(folder.rglob("*")) if p.is_file() and p.name!="verification.json"})
    cm.write_json(folder/"verification.json",report)
    print("PASS: 24 timing records, two warmups, physical units, frozen predictions and both summaries verified",flush=True)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-package",action="store_true")
    parser.add_argument("--run",type=Path)
    args = parser.parse_args()
    if args.check_package:
        check_package()
    elif args.run:
        verify(args.run.resolve())
    else:
        parser.error("Use --check-package or --run")
