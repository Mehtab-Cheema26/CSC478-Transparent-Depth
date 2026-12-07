"""Verify complete saved L515 arrays and regenerate corrected deterministic comparisons.

CPU analysis only. Does not perform inference, alter source data or update the final report.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "true"
import cv2
import numpy as np
import pandas as pd
import scipy
import anchord_control as ac
from align import (apply_affine, fit_affine, run_methods, run_patchwise, valid_mask)
from common import metrics
from metric_pilot_support import (CONDITIONS, MASK_NAMES, SEEDS, pilot_frames, read_depth, read_rows,
                                  relative_file, validate_unit_set, verify_row)
from prior_checks import geometry_diagnostics

ROOT = Path(__file__).resolve().parent.parent


def load_analysis():
    spec = importlib.util.spec_from_file_location("original_pilot_analysis", ROOT / "code/21_analyze_anchord_pilot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_identity(identity, frames):
    if (identity.get("kind") != "unit_corrected_transcg_l515_pilot_v1" or
            identity.get("loader") != "transcg_metric.load_frame" or identity.get("output_units") != "metres" or
            identity.get("depth_units_per_metre") != {"1": 1000., "2": 4000.} or
            identity.get("seeds") != list(SEEDS) or set(identity.get("conditions", [])) != set(CONDITIONS) or
            identity.get("n_frames") != 76 or identity.get("uncontrolled") is not False or identity.get("scale") != 1.0 or
            identity.get("frames_sha256") != ac.digest_json(sorted(frames, key=lambda f: (f["scene"], f["idx"], f["cam"]))) or
            not identity.get("smoke_gate", {}).get("report_sha256")):
        raise ValueError("Not the declared corrected L515 pilot identity")
    if identity["protocol_sha256"] != ac.digest_file(ROOT / "controls/transcg_metric_pilot_v1/PROTOCOL.md"):
        raise ValueError("Pilot protocol differs from the run")
    for name, digest in identity["code_sha256"].items():
        if ac.digest_file(ROOT / "code" / name) != digest:
            raise ValueError(f"Runner source changed since inference: {name}")


def check_keys(rows):
    seen = {}
    for row in rows:
        frame_seed = ac.unit_id(row)[:4]
        if frame_seed not in seen:
            seen[frame_seed] = ac.key_words(ac.frame_key(row["seed"], row["scene"], row["idx"], row["cam"]))
        if row["key"] != seen[frame_seed]:
            raise ValueError("Pilot key differs from the declared per-frame/per-seed key")


def empty_controls(folder, rows):
    by_unit = {ac.unit_id(row): row for row in rows}
    comparisons = []
    for row in rows:
        if row["condition"] in ("G:" + MASK_NAMES[0], "G:" + MASK_NAMES[1]) and row["mask_pixels"] == 0:
            first = by_unit[ac.unit_id(row)[:-1] + ("F",)]
            result = ac.results_match(first, row, read_depth(relative_file(folder, first["depth_file"])),
                                      read_depth(relative_file(folder, row["depth_file"])))
            result.update(unit=list(ac.unit_id(row)), input_fields_differ=ac.input_differences(first, row))
            result["passed"] &= not result["input_fields_differ"]
            comparisons.append(result)
    return dict(passed=all(r["passed"] for r in comparisons), pairs=len(comparisons), comparisons=comparisons,
                tolerances=dict(pixel_m=ac.PIXEL_TOL_M, mae_m=ac.MAE_TOL_M, init=ac.INIT_TOL))


def score(prediction, reference, target):
    result = metrics(prediction, reference, target)
    if not target.any():
        raise ValueError("No released reference support")
    if result is None:
        result = dict(n=0, **{k: None for k in ("mae", "rmse", "rel", "d105", "d110", "d125")})
    elif not all(np.isfinite(v) for v in result.values()):
        raise ValueError("Nonfinite deterministic score; no frame is skipped")
    support = target & np.isfinite(prediction) & (prediction > 0)
    return dict(**result, reference_pixels=int(target.sum()), cov=float(result["n"] / target.sum()),
                scored_support_sha256=ac.digest_json(np.packbits(support).tolist()))


def global_tables(rows, analysis):
    lines = ["", "## Corrected deterministic methods", "",
             "MAE means below use scorable frames, whose count is explicit. Coverage includes every frame.",
             "A method with missing support cannot be called better based only on its conditional MAE.", "",
             "| Mask | Method | Scorable frames | Mean glass MAE (cm) | Mean coverage |",
             "|---|---|---:|---:|---:|"]
    for (name, method), group in rows.groupby(["mask_name", "method"]):
        valid = group.mae.notna()
        value = f"{100 * group.loc[valid, 'mae'].mean():.3f}" if valid.any() else "undefined"
        lines.append(f"| {name} | {method} | {int(valid.sum())}/{len(group)} | {value} | {100 * group['cov'].mean():.2f}% |")
    lines += ["", "| Mask | Paired comparison | Mean difference (cm), scene-bootstrap 95% interval |",
              "|---|---|---|"]
    for name in MASK_NAMES:
        part = rows[rows.mask_name == name]
        for first, second in (("C2", "C"), ("D", "C2"), ("D", "C")):
            a = part[part.method == first].set_index(analysis.FRAME).sort_index()
            b = part[part.method == second].set_index(analysis.FRAME).sort_index()
            if (not a.index.equals(b.index) or a.mae.isna().any() or b.mae.isna().any() or
                    not (a.scored_support_sha256 == b.scored_support_sha256).all()):
                value = "Withheld: unequal or missing scored support"
            else:
                result = analysis.summarize(((a.mae - b.mae) * 100).to_frame("deterministic"))
                value = f"{result['mean']:+.3f} [{result['low']:+.3f}, {result['high']:+.3f}]"
            lines.append(f"| {name} | {first} minus {second} | {value} |")
    return "\n".join(lines) + "\n"


def deterministic_frame(frame, bundle):
    """Use the same algorithms/parameters, now on corrected metre-valued inputs."""
    sensor, truth, prior = bundle["sensor_m"], bundle["reference_m"], bundle["relative_prior"]
    target = bundle["reference_mask"] & (truth > 0)
    rows = []
    for name, field in zip(MASK_NAMES, ("predicted_mask", "unexpanded_mask", "reference_mask")):
        mask = bundle[field]
        predictions, fits = run_methods(prior, sensor, mask, space="depth")
        patchwise = run_patchwise(prior, sensor, mask, space="depth", patch=96)
        if predictions is None or patchwise is None:
            raise ValueError(f"Insufficient deterministic fitting pixels: {frame}, {name}")
        predictions.update(patchwise)
        for method, prediction in predictions.items():
            rows.append(dict(**frame, mask_name=name, method=method, **score(prediction, truth, target),
                             fit_C=list(fits["C"]), fit_D=list(fits["D"])))
    diagnostic = dict(**frame, **geometry_diagnostics(prior, truth, target))
    for name, retained in (("sensor_all", valid_mask(sensor)),
                           ("sensor_oracle_excluded", valid_mask(sensor) & ~bundle["reference_mask"])):
        fit = fit_affine(prior, sensor, retained, space="depth")
        if fit is None:
            raise ValueError("Insufficient standalone prior fitting pixels")
        values = score(apply_affine(prior, fit, space="depth"), truth, target)
        diagnostic.update({name + "_" + key: value for key, value in values.items()})
        diagnostic.update({name + "_scale": float(fit[0]), name + "_offset_m": float(fit[1])})
    return rows, diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    folder = args.run.resolve()
    frames = pilot_frames(ROOT)
    identity = json.loads((folder / "identity.json").read_text())
    validate_identity(identity, frames)
    rows = read_rows(folder / "rows.jsonl")
    validate_unit_set(rows, frames)
    inventory = json.loads((folder / "inputs.json").read_text())
    if ac.digest_json(inventory) != identity["inputs_sha256"]:
        raise ValueError("Input inventory changed")
    check_keys(rows)
    by_frame, bundle_hashes = {}, {}
    for n, row in enumerate(rows, 1):
        verify_row(folder, row)
        key = (row["scene"], row["idx"], row["cam"])
        if key in bundle_hashes and bundle_hashes[key] != row["input_bundle_sha256"]:
            raise ValueError("A frame used differing input bundles across conditions/seeds")
        bundle_hashes[key] = row["input_bundle_sha256"]
        by_frame[key] = row
        if n % 40 == 0:
            print(f"[{n}/{len(rows)}] full saved depth arrays and pixel scores verified", flush=True)
    controls = empty_controls(folder, rows)
    (folder / "empty_controls.json").write_text(json.dumps(controls, indent=2) + "\n")
    if not controls["passed"]:
        raise ValueError("Pilot empty-mask control failed; evidence retained, no comparative analysis written")
    deterministic, prior_rows = [], []
    for n, frame in enumerate(frames, 1):
        row = by_frame[tuple(frame[k] for k in ("scene", "idx", "cam"))]
        with np.load(relative_file(folder, row["input_bundle"]), allow_pickle=False) as bundle:
            key = f"{frame['scene']}_{frame['idx']}_{frame['cam']}"
            source = inventory[key]
            for prefix, field in (("corrected_sensor", "sensor_m"), ("corrected_reference", "reference_m")):
                expected = ac.describe_input(prefix, bundle[field])
                if any(source[k] != v for k, v in expected.items()):
                    raise ValueError("Saved metre-valued inputs differ from preflight fingerprints")
            simple, prior = deterministic_frame(frame, bundle)
        deterministic.extend(simple)
        prior_rows.append(prior)
        print(f"[{n}/76] corrected global/patchwise and standalone prior comparisons", flush=True)
    df, direct = pd.DataFrame(rows), pd.DataFrame(deterministic)
    analysis = load_analysis()
    # The strict expected-unit guard above is stronger than the historical row-count check.
    text, paired = analysis.analyze(df, identity, {name: direct[direct.mask_name == name] for name in MASK_NAMES})
    preamble = ["# Corrected-unit L515 pilot", "",
                "76 original development frames in 13 scenes, five seeds, 1,520 calls. L515 decoded by 4000 into metres.",
                "Primary: radius-3 predicted G minus F. Negative paired differences favor the first method.",
                "Historical L515 centimetre-labelled results are not pooled or rescaled. D435 and new-scene depth are not rerun here.",
                "All saved AnchorD outputs were independently rescored; empty-mask controls passed at the declared tolerances.",
                "Deterministic D comparisons were recomputed on the same corrected inputs. See the support counts and coverage below.", ""]
    direct.to_csv(folder / "deterministic.csv", index=False)
    pd.DataFrame(prior_rows).to_csv(folder / "standalone_prior.csv", index=False)
    paired.to_csv(folder / "paired.csv", index=False)
    (folder / "ANALYSIS.md").write_text("\n".join(preamble) + text + global_tables(direct, analysis), encoding="utf-8")
    prior_df = pd.DataFrame(prior_rows)
    summary_fields = ("sensor_all_mae", "sensor_oracle_excluded_mae", "sensor_all_cov", "sensor_oracle_excluded_cov",
                      "reference_affine_mae_m", "reference_constant_mae_m", "spearman")
    prior_summary = {name: float(prior_df[name].dropna().mean()) if prior_df[name].notna().any() else None
                     for name in summary_fields}
    (folder / "standalone_summary.json").write_text(json.dumps(dict(frames=76, scenes=13, **prior_summary,
        reference_fitted="Diagnostic fitted to scoring truth; not deployable test accuracy",
        defined_frame_counts={name: int(prior_df[name].notna().sum()) for name in summary_fields},
        undefined_spearman=int(prior_df.spearman.isna().sum())), indent=2) + "\n")
    sources = (Path(__file__).name, "metric_pilot_support.py", "21_analyze_anchord_pilot.py", "stats.py", "align.py", "prior_checks.py", "common.py")
    outputs = ("deterministic.csv", "standalone_prior.csv", "paired.csv", "ANALYSIS.md", "standalone_summary.json", "empty_controls.json")
    review = dict(passed=True, kind="corrected_l515_pilot_review_v1", calls=len(rows), frames=76, scenes=13,
                  identity_sha256=ac.digest_file(folder / "identity.json"), ledger_sha256=ac.digest_file(folder / "rows.jsonl"),
                  pixel_rescored_maps=len(rows), empty_pairs=controls["pairs"],
                  source_sha256={name: ac.digest_file(ROOT / "code" / name) for name in sources},
                  output_sha256={name: ac.digest_file(folder / name) for name in outputs},
                  versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                opencv=cv2.__version__, pandas=pd.__version__), publication="Not published by this tool")
    (folder / "review.json").write_text(json.dumps(review, indent=2) + "\n")
    print("COMPLETE: corrected pilot arrays, controls and analysis verified", flush=True)


if __name__ == "__main__":
    main()
