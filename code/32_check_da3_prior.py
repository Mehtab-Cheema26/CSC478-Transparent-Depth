"""Evaluate a verified original or separately recorded fresh DA3 prior without sensor-output fusion.

CPU only. Does not regenerate or alter cache files. See controls/final_checks_v1/PROTOCOL.md.
"""
import argparse
import csv
import json
from pathlib import Path
import platform

import numpy as np
import common
from common import CAMS, metrics
from align import apply_affine, fit_affine, valid_mask
import cleargrasp_masks as cm
from prior_checks import check_fingerprints, geometry_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", nargs="+", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--cache-kind", choices=["original", "fresh"], default="original")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = cm.ROOT / ("results/standalone_da3_fresh_v1" if args.cache_kind == "fresh" else "results/standalone_da3_v1")
    manifest = cm.ROOT / "manifest.json"
    expected_manifest = "8687675134654ca5c203c0d8efea350b0d9e343acce75e0567fde66fbb162bcd"
    if cm.sha256(manifest) != expected_manifest:
        raise ValueError("Pilot manifest differs from the frozen 152-frame set")
    if args.out.exists():
        raise ValueError("Output already exists; preserve it and choose a new --out")
    common.DATA_DIRS[:] = [str(path.resolve()) for path in args.data_root]
    frames = json.loads(manifest.read_text())
    original = json.loads((cm.ROOT / "results/anchord_pilot_v1/inputs.json").read_text())
    cache_identity = None
    if args.cache_kind == "fresh":
        import da3_runtime
        cache_identity = json.loads((args.cache_dir / "identity.json").read_text())
        fresh_receipt = json.loads((args.cache_dir / "receipt.json").read_text())
        expected_keys = {f"{r['scene']}_{r['idx']}_{r['cam']}" for r in frames}
        if (cache_identity.get("kind") != "fresh_transcg_da3_diagnostic_v1" or
                cache_identity.get("manifest_sha256") != expected_manifest or
                cache_identity.get("n_frames") != 152 or
                cache_identity["checkpoint"]["repo_id"] != da3_runtime.MODEL_ID or
                cache_identity["checkpoint"]["revision"] != da3_runtime.MODEL_REVISION or
                cache_identity["da3_source"]["commit"] != da3_runtime.SOURCE_REVISION or
                cache_identity["inference"] != dict(model="mono", process_res="image_width", resize="nearest", dtype="float32") or
                not fresh_receipt.get("complete") or set(fresh_receipt["frames"]) != expected_keys):
            raise ValueError("Fresh cache provenance is incomplete or uses different declared settings")
    inputs = {}
    for row in frames:
        key = f"{row['scene']}_{row['idx']}_{row['cam']}"
        base = Path(common.scene_dir(row["scene"])) / str(row["idx"])
        cache = args.cache_dir / "DA3MONO-LARGE" / f"{key}_s1.0.npy"
        paths = dict(da3_cache=cache, **{f"depth{row['cam']}{suffix}.png": base / f"depth{row['cam']}{suffix}.png"
                                     for suffix in ("", "-gt", "-gt-mask")})
        inputs[key] = {name: cm.sha256(path) for name, path in paths.items()}
        check_fingerprints(inputs[key], original[key], args.cache_kind)
        if args.cache_kind == "fresh":
            if inputs[key]["da3_cache"] != fresh_receipt["frames"][key]["sha256"]:
                raise ValueError(f"Fresh prior differs from its receipt: {key}")
            if set(cache_identity["inputs"][key]) != {f"rgb{row['cam']}.png", *paths.keys() - {"da3_cache"}}:
                raise ValueError(f"Fresh diagnostic input inventory is incomplete: {key}")
            for name, checksum in cache_identity["inputs"][key].items():
                if cm.sha256(base / name) != checksum:
                    raise ValueError(f"Fresh diagnostic input changed: {key}/{name}")
    print(f"PASS: all 152 data fingerprints verified; cache kind={args.cache_kind}", flush=True)
    records = []
    for number, row in enumerate(frames, 1):
        key = f"{row['scene']}_{row['idx']}_{row['cam']}"
        frame = common.load_frame(**row)
        prior = np.load(args.cache_dir / "DA3MONO-LARGE" / f"{key}_s1.0.npy")
        if prior.shape != frame["sen"].shape or not np.isfinite(prior).all():
            raise ValueError(f"Invalid DA3 cache: {key}")
        target = frame["mask"] & (frame["gt"] > 0)
        record = dict(frame_key=key, **row, camera=CAMS[row["cam"]], reference_pixels=int(target.sum()),
                      **geometry_diagnostics(prior, frame["gt"], target))
        valid = valid_mask(frame["sen"])
        for name, retained in (("sensor_all", valid), ("sensor_oracle_excluded", valid & ~frame["mask"])):
            parameters = fit_affine(prior, frame["sen"], retained, space="depth")
            if parameters is None:
                raise ValueError(f"Too few alignment pixels: {key}, {name}")
            prediction = apply_affine(prior, parameters, space="depth")
            score = metrics(prediction, frame["gt"], target)
            if score is None:
                raise ValueError(f"No scorable standalone prior pixels: {key}, {name}")
            coverage = float((np.isfinite(prediction[target]) & (prediction[target] > 0)).mean())
            record.update({f"{name}_{field}": value for field, value in score.items()})
            record.update({f"{name}_coverage": coverage, f"{name}_scale": float(parameters[0]),
                           f"{name}_offset_m": float(parameters[1])})
        records.append(record)
        print(f"[{number}/{len(frames)}] {key}", flush=True)
    args.out.mkdir(parents=True)
    with (args.out / "per_frame.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = []
    names = ("sensor_all_mae", "sensor_oracle_excluded_mae", "sensor_all_coverage", "sensor_oracle_excluded_coverage",
             "reference_affine_mae_m", "reference_constant_mae_m", "spearman")
    for camera in ("D435", "L515", "overall"):
        selected = [r for r in records if camera == "overall" or r["camera"] == camera]
        aggregate = dict(camera=camera, frames=len(selected),
                         undefined_spearman=sum(r["spearman"] is None for r in selected),
                         negative_scales=sum(r["negative_scale"] for r in selected))
        for name in names:
            values = [r[name] for r in selected if r[name] is not None]
            aggregate[name] = float(np.mean(values)) if values else None
        summary.append(aggregate)
    cm.write_json(args.out / "summary.json", summary)
    import scipy
    import cv2
    protocol = "final_checks_fresh_v1" if args.cache_kind == "fresh" else "final_checks_v1"
    cm.write_json(args.out / "identity.json", dict(manifest_sha256=expected_manifest, inputs=inputs,
                  cache_kind=args.cache_kind, fresh_cache_identity=cache_identity,
                  historical_cache_matches=sum(inputs[key]["da3_cache"] == original[key]["da3_cache"] for key in inputs),
                  protocol_sha256=cm.sha256(cm.ROOT / f"controls/{protocol}/PROTOCOL.md"),
                  versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__),
                  code_sha256={name: cm.sha256(Path(__file__).with_name(name))
                  for name in ("32_check_da3_prior.py", "prior_checks.py", "align.py", "common.py")}))
    lines = ["# Standalone DA3 prior checks", "", f"Cache kind: {args.cache_kind}. 152 development frames; no sensor values copied into outputs.", "",
             "Sensor-aligned priors use the existing depth-space affine fitter.",
             "Reference-affine values fit to the scoring reference itself: diagnostic only, not deployable accuracy.",
             "Oracle-excluded sensor alignment uses reference masks. Background is not independently evaluated.", "",
             "| Camera | Frames | Sensor-all MAE (cm) | Oracle-excluded MAE (cm) | Reference-affine MAE (cm) | Mean Spearman | Undefined |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        rho = "undefined" if row["spearman"] is None else f"{row['spearman']:.4f}"
        lines.append(f"| {row['camera']} | {row['frames']} | {100 * row['sensor_all_mae']:.3f} | "
                     f"{100 * row['sensor_oracle_excluded_mae']:.3f} | {100 * row['reference_affine_mae_m']:.3f} | "
                     f"{rho} | {row['undefined_spearman']} |")
    lines += ["", "Inspect coverage, fitted parameters and the constant-reference diagnostic in the CSV/JSON.",
              "A low reference-fitted error alone does not establish useful geometry; a flat reference can be fitted by a constant."]
    if args.cache_kind == "fresh":
        lines += ["", "This is a separately generated diagnostic cache, not a claimed reproduction of historical F/G results."]
    (args.out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
