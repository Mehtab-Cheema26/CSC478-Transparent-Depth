"""Corrected-unit smoke controls in separate processes, with saved depth arrays.

Runs 72 calls: reference, reversed order and stopped/resumed, 24 calls each.
Does not start the full pilot or select new frames/settings.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import anchord_control as ac
from common import metrics
from metric_run_support import CONDITIONS, output_path, validate_selection

ROOT = Path(__file__).resolve().parent.parent


def read_pass(folder):
    rows = ac.read_ledger(folder / "rows.jsonl")
    return {ac.unit_id(row):row for row in rows}


def saved_depth(folder, row):
    with np.load(folder / row["depth_file"], allow_pickle=False) as saved:
        return saved["depth"]


def compare_passes(reference_folder, candidate_folder):
    reference, candidate = read_pass(reference_folder), read_pass(candidate_folder)
    if set(reference) != set(candidate):
        raise ValueError("Reference and repeated pass have different unit sets")
    comparisons = []
    for unit in sorted(reference):
        first, second = reference[unit], candidate[unit]
        result = ac.results_match(first, second, saved_depth(reference_folder,first), saved_depth(candidate_folder,second))
        differences = ac.input_differences(first,second)
        result.update(unit=list(unit), input_fields_differ=differences)
        result["passed"] = result["passed"] and not differences and first["n"] == second["n"]
        comparisons.append(result)
    return comparisons


def check_saved_metrics(folder, rows):
    for row in rows.values():
        for field in ("depth_file", "input_bundle"):
            if ac.digest_file(folder / row[field]) != row[field+"_sha256"]:
                raise ValueError("Saved output/bundle checksum differs")
        with np.load(folder / row["input_bundle"], allow_pickle=False) as inputs:
            region = inputs["reference_mask"] & (inputs["reference_m"] > 0)
            scores = metrics(saved_depth(folder,row), inputs["reference_m"], region)
            if scores is None or row["n"] != int(region.sum()) or row["cov"] != 1:
                raise ValueError("Scored reference support is incomplete")
            for name,value in scores.items():
                if not np.isclose(value,row[name],rtol=1e-10,atol=1e-12):
                    raise ValueError(f"Saved array does not reproduce {name}")
            _,mask_name = ac.parse_condition(row["condition"])
            mask = None if mask_name is None else inputs["reference_mask"] if mask_name == "oracle" else inputs["predicted_mask"]
            expected = dict(**ac.describe_input("sensor",ac.sensor_input(inputs["sensor_m"],mask)),
                            **ac.describe_input("mde",inputs["relative_prior"]))
            if ac.input_differences(row,expected):
                raise ValueError("Recorded actual model inputs differ from corrected saved inputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--data-root",type=Path,nargs="+",required=True)
    parser.add_argument("--cache-dir",type=Path,required=True)
    args = parser.parse_args()
    base = output_path(ROOT,args.out)
    if base.exists():
        raise FileExistsError("Choose a new smoke output name")
    base.mkdir(parents=True)
    frames = validate_selection(json.loads((ROOT / "controls/pilot_masks/smoke_frames.json").read_text()),[0,1],CONDITIONS)
    expected = {(r["scene"],r["idx"],r["cam"],s,c) for r in frames for s in (0,1) for c in CONDITIONS}
    stages = []

    def run(label, extra=()):
        name = str(Path(args.out) / label)
        command = [sys.executable,"-u",str(ROOT / "code/39_run_transcg_metric_smoke.py"),"--out",name,
                   "--data-root",*[str(path) for path in args.data_root],"--cache-dir",str(args.cache_dir),*extra]
        print(f"Stage: {label}",flush=True)
        subprocess.run(command,check=True)
        stages.append(label)
        return output_path(ROOT,name)

    try:
        reference_folder = run("reference")
        reverse_folder = run("reversed",["--seeds","1,0","--reverse-frames","--reverse-methods"])
        resume_folder = run("resumed",["--stop-after","7"])
        partial_count = len(read_pass(resume_folder))
        # Exercise the existing ledger's interrupted-line recovery in this new run only.
        with (resume_folder / "rows.jsonl").open("ab") as stream:
            stream.write(b'{"scene":41,"idx"')
        run("resumed")
        folders = [reference_folder,reverse_folder,resume_folder]
        by_folder = [read_pass(path) for path in folders]
        identities = [json.loads((path / "identity.json").read_text()) for path in folders]
        checks = []

        def record(name,passed,detail):
            checks.append(dict(check=name,passed=bool(passed),detail=detail))

        record("Exact manifest/condition/seed coverage",all(set(rows)==expected for rows in by_folder),"24 units per completed pass")
        record("Same corrected identity across orders/resume",all(value==identities[0] for value in identities),
               "Includes decoder, unit divisors, sources, priors, masks, solver and environment")
        record("Correct metric decoder is declared",identities[0]["loader"]=="transcg_metric.load_frame" and
               identities[0]["depth_units_per_metre"]=={"1":1000.,"2":4000.},"D435 /1000; L515 /4000")
        for path,rows in zip(folders,by_folder):
            check_saved_metrics(path,rows)
        record("Array hashes, actual inputs and pixel-recomputed metrics",True,
               f"{sum(len(rows) for rows in by_folder)} completed output arrays checked")
        # Parent key validation also uses the recorded, working import order.
        import torch
        torch.ones(1,device="cuda")
        reference = by_folder[0]
        declared = all(row["key"]==ac.key_words(ac.frame_key(row["seed"],row["scene"],row["idx"],row["cam"])) for row in reference.values())
        grouped = {}
        for unit,row in reference.items():
            grouped.setdefault(unit[:4],[]).append(tuple(row["key"]))
        record("Declared keys shared within frame/seed",declared and all(len(set(keys))==1 for keys in grouped.values()) and
               len({keys[0] for keys in grouped.values()})==8,"Eight frame/seed keys, independent of condition")
        pairs = []
        empty_frames = [tuple(r[name] for name in ("scene","idx","cam")) for r in
                        json.loads((ROOT / "controls/pilot_masks/smoke_frames.json").read_text()) if r["case"]=="empty"]
        equal_inputs = True
        for frame in empty_frames:
            for seed in (0,1):
                first = reference[frame+(seed,"F")]
                second = reference[frame+(seed,"G:gdino_sam2_glass_dilate3")]
                equal_inputs &= second["mask_pixels"]==0 and not ac.input_differences(first,second)
                pairs.append(ac.results_match(first,second,saved_depth(reference_folder,first),saved_depth(reference_folder,second)))
        record("Empty predicted-mask inputs equal F",equal_inputs,"Four empty frame/seed pairs")
        record("Empty predicted-mask outputs match within declared tolerances",all(pair["passed"] for pair in pairs),pairs)
        reversed_comparisons = compare_passes(reference_folder,reverse_folder)
        resumed_comparisons = compare_passes(reference_folder,resume_folder)
        record("Fresh process with frame/method/seed orders reversed",all(r["passed"] for r in reversed_comparisons),reversed_comparisons)
        record("Stopped/resumed output matches uninterrupted output",all(r["passed"] for r in resumed_comparisons),resumed_comparisons)
        starts = [json.loads(line) for line in (resume_folder / "runlog.jsonl").read_text().splitlines()]
        record("Resume does not lose or repeat completed units",partial_count==7 and len(starts)==2 and
               starts[1]["already_done"]==7 and starts[1]["to_do"]==17,"Seven completed units, then seventeen remaining")
        report = dict(passed=all(check["passed"] for check in checks),kind="corrected_metric_smoke_v1",calls=72,
                      tolerances=dict(pixel_m=ac.PIXEL_TOL_M,mae_m=ac.MAE_TOL_M,init=ac.INIT_TOL),
                      checks=checks,identity=identities[0],
                      controller_sha256=ac.digest_file(Path(__file__)),
                      scope="Four diagnostic frames only; no corrected pilot conclusion or full run has started")
    except Exception as error:
        report = dict(passed=False,kind="corrected_metric_smoke_v1",error=f"{type(error).__name__}: {error}",stages_completed=stages)
    (base / "report.json").write_text(json.dumps(report,indent=2)+"\n")
    lines = ["# Corrected-unit smoke controls: "+("PASS" if report["passed"] else "FAIL"),"",
             "Scope: four fixed diagnostic frames. The corrected repeated-seed pilot remains pending.",""]
    for check in report.get("checks",[]):
        lines.append(f"- {'PASS' if check['passed'] else 'FAIL'}: {check['check']}")
    if "error" in report:
        lines.append(report["error"])
    (base / "REPORT.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines),flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
