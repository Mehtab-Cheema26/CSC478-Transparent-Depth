"""Offline checks for selection, preservation, resume and cohort reporting."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import expansion_protocol as frozen


def module(filename):
    spec = importlib.util.spec_from_file_location(filename, Path(__file__).with_name(filename + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


prepare = module("13_prepare_expansion")
predict = module("11_predict_masks")
report = module("14_summarize_expansion")
ROOT = Path(__file__).resolve().parent.parent


class SelectionTests(unittest.TestCase):
    def test_preserves_pilot_deterministic_52_scene_selection(self):
        available = {(scene, idx, cam) for scene in range(1, 53) for idx in range(30) for cam in (1, 2)}
        pilot = [dict(scene=scene, idx=idx, cam=cam) for scene in range(1, 14) for idx in (3, 8, 12, 17, 21, 26) for cam in (1, 2)]
        available.remove((1, 3, 2))
        pilot.remove(dict(scene=1, idx=3, cam=2))
        selected = prepare.select_frames(available, pilot, range(1, 53))
        self.assertEqual(selected, prepare.select_frames(available, pilot, range(1, 53)))
        self.assertEqual(len(selected), 1039)
        self.assertTrue(all(row in selected for row in pilot))
        for scene in range(1, 53):
            self.assertEqual(len({row["idx"] for row in selected if row["scene"] == scene}), 10)
        self.assertEqual(sum(row["scene"] > 13 for row in selected), 780)

    def test_incomplete_frame_is_ineligible(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for name in prepare.frame_names(5, 1, 1):
                archive.writestr(name, b"data")
            for name in prepare.frame_names(5, 1, 2)[:-1]:
                archive.writestr(name, b"data")
        with zipfile.ZipFile(buffer) as archive:
            self.assertEqual(prepare.available_frames(archive, {5}), {(5, 1, 1)})

    def test_missing_pilot_frame_fails(self):
        with self.assertRaisesRegex(ValueError, "pilot frame"):
            prepare.select_frames(set(), [dict(scene=1, idx=0, cam=1)], {1})

    def test_insufficient_views_fail(self):
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            prepare.choose_views(range(3), [], 10, 0)


class IdentityTests(unittest.TestCase):
    def test_jsonl_digest_is_portable_without_changing_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.jsonl"
            lf = b'{"mae":0.1}\n{"mae":0.2}\n'
            path.write_bytes(lf)
            expected = frozen.file_digest(path)
            path.write_bytes(lf.replace(b"\n", b"\r\n"))
            self.assertEqual(frozen.file_digest(path), expected)
            path.write_bytes(b'{"mae":0.3}\n')
            self.assertNotEqual(frozen.file_digest(path), expected)

    def test_committed_git_blobs_match_all_protected_hashes(self):
        protocol = json.loads((ROOT / frozen.PROTOCOL_PATH).read_text())
        protected = protocol["protected_pilot_files"]
        requests = "".join(f"HEAD:{name}\n" for name in protected).encode()
        output = subprocess.check_output(["git", "cat-file", "--batch"], input=requests, cwd=ROOT)
        offset = 0
        for relative, expected in protected.items():
            end = output.index(b"\n", offset)
            size = int(output[offset:end].split()[-1])
            payload = output[end + 1:end + 1 + size]
            offset = end + size + 2
            if Path(relative).suffix in (".json", ".jsonl", ".csv", ".md", ".txt"):
                payload = payload.replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(payload).hexdigest(), expected, relative)

    def test_committed_protocol_preserves_every_pilot_artifact(self):
        protocol, rows = frozen.load_protocol(ROOT, ROOT / frozen.PROTOCOL_PATH)
        self.assertEqual(len(rows), 1036)
        self.assertEqual(len(protocol["new_scenes"]), 39)
        for row in frozen.read_rows(ROOT / "manifest.json"):
            self.assertIn(row, rows)

    def test_default_config_is_backward_compatible(self):
        args = predict.parse_args(["--prompt", "glass", "--dilate", "3"])
        rows, data, name, config, protocol = predict.run_identity(ROOT, args)
        self.assertEqual(len(rows), 152)
        self.assertEqual(name, "gdino_sam2_glass_dilate3")
        self.assertIsNone(data)
        self.assertIsNone(protocol)
        self.assertEqual(config, json.loads((ROOT / "masks" / name / "config.json").read_text()))

    def test_custom_manifest_requires_distinct_output(self):
        for args in (["--manifest", "other.json"], ["--output-name", "../pilot"],
                     ["--output-name", "gdino_sam2_glass"], ["--protocol", "protocol.json"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                predict.parse_args(args)

    def expansion_args(self, **overrides):
        args = predict.parse_args(["--prompt", "glass", "--dilate", "3", "--manifest", frozen.MANIFEST_PATH,
                                   "--output-name", frozen.OUTPUT_NAME, "--data-root", frozen.DATA_DIRECTORY,
                                   "--protocol", frozen.PROTOCOL_PATH])
        for name, value in overrides.items():
            setattr(args, name, value)
        return args

    def test_frozen_model_revisions_and_separate_paths(self):
        rows, data, name, config, protocol = predict.run_identity(ROOT, self.expansion_args())
        self.assertEqual(data, ROOT / frozen.DATA_DIRECTORY)
        self.assertEqual(name, frozen.OUTPUT_NAME)
        self.assertEqual(config["detector_revision"], frozen.SETTINGS["detector_revision"])
        self.assertEqual(config["segmenter_revision"], frozen.SETTINGS["segmenter_revision"])
        self.assertEqual(config["protocol_sha256"], frozen.json_digest(protocol))
        rgb, gt = predict.frame_files(ROOT, rows[0], data)
        self.assertTrue(rgb.is_relative_to(data))
        self.assertTrue(gt.is_relative_to(data))

    def test_changed_settings_or_paths_fail(self):
        for overrides in (dict(prompt="plastic cup"), dict(dilate=0), dict(box_threshold=0.2),
                          dict(text_threshold=0.2), dict(detector="other"), dict(data_root=Path("other"))):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "differ"):
                predict.run_identity(ROOT, self.expansion_args(**overrides))

    def test_modified_pilot_artifact_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_bytes(b"[]\n")
            (root / "masks/pilot").mkdir(parents=True)
            mask = root / "masks/pilot/a.png"
            mask.write_bytes(b"original")
            snapshot = frozen.pilot_snapshot(root)
            with patch.object(frozen, "PILOT_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest()):
                frozen.verify_pilot(root, snapshot)
                mask.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Protected pilot"):
                    frozen.verify_pilot(root, snapshot)

    def test_frozen_file_refuses_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "new.json"
            frozen.save_new_json(path, {"a": 1})
            frozen.save_new_json(path, {"a": 1})
            with self.assertRaisesRegex(ValueError, "differs"):
                frozen.save_new_json(path, {"a": 2})


class AcquisitionTests(unittest.TestCase):
    def test_download_verify_resume_and_preserve_corrupt_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [dict(scene=5, idx=1, cam=1)]
            payloads = {}
            descriptions = {}
            header = prepare.acquire.PNG_SIGNATURE + struct.pack(">I4sIIBBBBBI", 13, b"IHDR", 1280, 720, 8, 2, 0, 0, 0, 0)
            for key, wanted in prepare.wanted_files(rows).items():
                buffer = io.BytesIO()
                with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                    for name in wanted:
                        archive.writestr(name, b'{"test":[5]}' if key == "info" else header)
                payloads[prepare.acquire.archive_url(key, "huggingface")] = buffer.getvalue()
                reader = io.BytesIO(buffer.getvalue())
                reader.size = len(buffer.getvalue())
                with zipfile.ZipFile(reader) as archive:
                    descriptions[str(key)] = prepare.describe_archive(reader, prepare.acquire.select_entries(archive, wanted))
            protocol = dict(archives=descriptions, protected_pilot_files={})

            def reader(url):
                stream = io.BytesIO(payloads[url])
                stream.size = len(payloads[url])
                return stream

            with patch.object(prepare.acquire, "RangeReader", reader), patch.object(prepare, "verify_pilot"), \
                    contextlib.redirect_stdout(io.StringIO()):
                prepare.download(root, protocol, rows, 5)
                paths = list(root.rglob("*.png"))
                self.assertEqual(len(paths), 4)
                timestamps = {path: path.stat().st_mtime_ns for path in paths}
                prepare.verify_data(root, protocol, rows)
                prepare.download(root, protocol, rows, 5)
                self.assertEqual(timestamps, {path: path.stat().st_mtime_ns for path in paths})
                paths[0].write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "preserved"):
                    prepare.download(root, protocol, rows, 5)
                self.assertEqual(paths[0].read_bytes(), b"corrupt")


class ReportingTests(unittest.TestCase):
    def test_custom_manifest_scores_existing_masks_without_touching_pilot(self):
        import numpy as np
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [dict(scene=5, idx=1, cam=cam) for cam in (1, 2)]
            pilot = root / "manifest.json"
            pilot.write_bytes(b"preserved pilot manifest")
            (root / "expanded.json").write_text(json.dumps(rows))
            (root / "masks/offline_expansion").mkdir(parents=True)
            mask = np.zeros((720, 1280), dtype=np.uint8)
            mask[200:400, 300:600] = 255
            for row in rows:
                folder = root / "data/scene5/1"
                folder.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (1280, 720), "white").save(folder / f"rgb{row['cam']}.png")
                Image.fromarray(mask).save(folder / f"depth{row['cam']}-gt-mask.png")
                Image.fromarray(mask).save(root / f"masks/offline_expansion/5_1_{row['cam']}.png")
            argv = ["--manifest", "expanded.json", "--output-name", "offline_expansion", "--data-root", "data", "--score-only"]
            _, _, _, config, _ = predict.run_identity(root, predict.parse_args(argv))
            (root / "masks/offline_expansion/config.json").write_text(json.dumps(config))
            with patch.object(predict, "__file__", str(root / "code/11_predict_masks.py")), \
                    patch.object(sys, "argv", ["predict", *argv]), contextlib.redirect_stdout(io.StringIO()):
                predict.main()
            import pandas as pd
            table = pd.read_csv(root / "results/predicted_masks/offline_expansion/per_frame.csv")
            self.assertEqual(len(table), 2)
            self.assertTrue((table[["iou", "precision", "recall"]] == 1).all().all())
            self.assertEqual(pilot.read_bytes(), b"preserved pilot manifest")
            self.assertFalse((root / "results/predicted_masks/gdino_sam2_glass").exists())

    def test_disjoint_cohorts_and_full_coverage_requirement(self):
        import pandas as pd
        rows = [dict(scene=scene, idx=0, cam=cam) for scene in range(1, 53) for cam in (1, 2)]
        table = pd.DataFrame([dict(**row, camera={1: "D435", 2: "L515"}[row["cam"]],
                                  iou=0.1 if row["scene"] <= 13 else 0.8, precision=0.9, recall=0.8,
                                  predicted_pixels=100, gt_pixels=100) for row in rows])
        report.validate_table(table, rows)
        result = report.summarize(table, dict(new_scenes=list(range(14, 53)), test_scenes=list(range(1, 53))), n_boot=50)
        new = next(row for row in result if row["cohort"] == "new_39" and row["camera"] == "overall")
        self.assertEqual(new["frames"], 78)
        self.assertEqual(new["scenes"], 39)
        self.assertAlmostEqual(new["iou"], 0.8)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            report.validate_table(table.iloc[:-1], rows)
        duplicated = table.copy()
        duplicated.iloc[0] = duplicated.iloc[1]
        with self.assertRaisesRegex(ValueError, "exactly once"):
            report.validate_table(duplicated, rows)

    def test_bad_scores_rejected(self):
        import pandas as pd
        row = dict(scene=1, idx=0, cam=1)
        table = pd.DataFrame([dict(**row, camera="D435", iou=float("nan"), precision=1.0,
                                   recall=1.0, predicted_pixels=1, gt_pixels=1)])
        with self.assertRaisesRegex(ValueError, "Invalid mask quality"):
            report.validate_table(table, [row])


if __name__ == "__main__":
    unittest.main()
