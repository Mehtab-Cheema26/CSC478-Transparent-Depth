"""Generate ClearGrasp masks with the unchanged TransCG predictor and frozen settings.

Run --check-data first. No mask/reference-based setting selection is performed.
Partial smoke runs use the same masks, with reports under first_N; rerun without
--limit to finish all 286. A score-only run never loads the neural networks.
"""
import argparse
import csv
import json
from pathlib import Path
import time
from types import SimpleNamespace

import cleargrasp_masks as cm


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Existing extracted folder containing real-test and real-val")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0 or args.limit > 286:
        parser.error("--limit must be between 0 and 286")
    import cleargrasp_data as cg
    import numpy as np
    from PIL import Image
    from maskio import mask_scores

    frozen = cm.settings()
    manifest_path = cm.ROOT / "cleargrasp_manifest.json"
    all_rows = cm.read_manifest(manifest_path)
    rows = all_rows[:args.limit or None]
    inventory = cm.verify_inputs(args.data_root, rows)
    if args.check_data:
        print(f"PASS: {len(rows)} frames verified; no models loaded or outputs changed", flush=True)
        return

    folder = cm.ROOT / "masks" / cm.OUTPUT_NAME
    code_names = ("29_cleargrasp_masks.py", "cleargrasp_masks.py", "11_predict_masks.py", "cleargrasp_data.py", "maskio.py")
    config = dict(dataset="cleargrasp", output_name=cm.OUTPUT_NAME, settings=frozen,
                  manifest_sha256=cm.sha256(manifest_path), expected_frames=286,
                  code_sha256={name: cm.sha256(Path(__file__).with_name(name)) for name in code_names},
                  mask_encoding="single-channel uint8 PNG, 0=background, 255=selected",
                  reference_encoding="ClearGrasp loader convention: first channel > 0")
    config_path = folder / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Existing masks use different settings/code/manifest; refusing to overwrite")
    elif folder.exists() and any(folder.iterdir()):
        raise ValueError("Unconfigured output folder is not safe to resume")
    if args.score_only and not config_path.exists():
        raise ValueError("No configured run to score")
    folder.mkdir(parents=True, exist_ok=True)
    cm.write_json(config_path, config)
    receipt_path = folder / "mask_receipt.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    expected_names = {cg.frame_key(row) + ".png" for row in all_rows}
    unexpected = [p.name for p in folder.glob("*.png") if p.name not in expected_names]
    if unexpected:
        raise ValueError(f"Unexpected PNG files in output: {unexpected[:3]}")
    pending = []
    for row in rows:
        key = cg.frame_key(row)
        destination = folder / (key + ".png")
        if destination.exists():
            if key not in receipt or cm.sha256(destination) != receipt[key]["png_sha256"]:
                raise ValueError(f"Unrecorded or modified prediction: {destination}")
            cm.load_prediction(destination, inventory[key]["shape"])
        else:
            if key in receipt:
                raise ValueError(f"Recorded prediction is now missing: {destination}")
            pending.append(row)
    if args.score_only and pending:
        raise ValueError(f"{len(pending)} predictions missing; score-only will not generate them")

    predictor = cm.module("11_predict_masks")
    predict_args = SimpleNamespace(prompt=frozen["prompt"], box_threshold=frozen["box_threshold"],
                                   text_threshold=frozen["text_threshold"], device="cuda")
    if pending:
        # Uses the original torch/transformers versions, cached pinned revisions,
        # GPU-idle check and model-loading path from the verified diagnostic run.
        diagnostic = cm.module("19_diagnose_masks")
        models, versions = diagnostic.load_models(frozen)
        cm.write_json(folder / "versions.json", versions)
    records = []
    for number, row in enumerate(rows, 1):
        started = time.perf_counter()
        key = cg.frame_key(row)
        destination = folder / (key + ".png")
        with Image.open(cg.file_path(str(args.data_root), row, "mask")) as source:
            reference = np.asarray(source)
        if reference.ndim == 3:
            reference = reference[..., 0]
        reference = reference > 0
        status = "resumed"
        if not destination.exists():
            with Image.open(cg.file_path(str(args.data_root), row, "rgb")) as source:
                image = source.convert("RGB")
            mask = cm.dilate(predictor.predict(image, predict_args, *models), frozen["dilation_radius"])
            if mask.shape != reference.shape:
                raise ValueError(f"Wrong full-resolution prediction dimensions: {key}")
            cm.save_prediction(destination, mask)
            receipt[key] = dict(png_sha256=cm.sha256(destination), shape=list(mask.shape),
                                predicted_pixels=int(mask.sum()), input_sha256=row["sha256"])
            cm.write_json(receipt_path, receipt)
            status = "generated"
        mask = cm.load_prediction(destination, reference.shape)
        scores = mask_scores(mask, reference)
        records.append(dict(frame_key=key, split=row["split"], camera=row["camera"], id=row["id"],
                            **scores, predicted_pixels=int(mask.sum()), gt_pixels=int(reference.sum()),
                            height=mask.shape[0], width=mask.shape[1], png_sha256=cm.sha256(destination)))
        print(f"[{number}/{len(rows)}] {key} {status}, IoU {scores['iou']:.4f}, "
              f"{time.perf_counter() - started:.1f}s", flush=True)

    report = cm.ROOT / "results/predicted_masks" / cm.OUTPUT_NAME
    if args.limit:
        report /= f"first_{len(rows)}"
    report.mkdir(parents=True, exist_ok=True)
    csv_file(report / "per_frame.csv", records)
    summary = cm.summarize(records)
    csv_file(report / "summary.csv", summary)
    cm.write_json(report / "identity.json", dict(config=config, inputs=inventory, frames=len(rows),
                                               complete=len(rows) == 286,
                                               per_frame_sha256=cm.sha256(report / "per_frame.csv")))
    lines = ["# ClearGrasp frozen mask evaluation", "",
             'Prompt "glass", box 0.30, text 0.25, radius-3 elliptical dilation; no retuning.', "",
             "Means are averages of per-frame scores. Reference masks are the released ClearGrasp masks.",
             "Real-val is reported separately from real-test. The combined total is descriptive.", "",
             "| Split | Camera | Frames | IoU | Precision | Recall | Empty |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['split']} | {row['camera']} | {row['frames']} | {row['iou']:.2%} | "
                     f"{row['precision']:.2%} | {row['recall']:.2%} | {row['empty']} |")
    (report / "MASK_QUALITY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"{'COMPLETE' if len(rows) == 286 else 'PARTIAL'}: {len(rows)} masks checked in {folder}", flush=True)


if __name__ == "__main__":
    main()
