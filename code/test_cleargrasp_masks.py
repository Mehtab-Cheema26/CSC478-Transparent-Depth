"""Offline tests for ClearGrasp mask naming, image contracts, scoring and frozen settings."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import cleargrasp_data as cg
import cleargrasp_masks as cm
from maskio import mask_scores


class ClearGraspMasksTest(unittest.TestCase):
    def test_full_key_prevents_collisions(self):
        keys = {cg.frame_key(dict(split=s, camera=c, id="000000007")) for s, c in cg.FOLDERS}
        self.assertEqual(len(keys), 3)
        self.assertIn("cg_real-test_d415_000000007", keys)

    def test_official_manifest_has_all_frames(self):
        rows = cm.read_manifest(cm.ROOT / "cleargrasp_manifest.json")
        self.assertEqual(len(rows), 286)
        self.assertEqual({(r["split"], r["camera"]) for r in rows}, cm.FOLDERS)

    def test_manifest_duplicate_or_unsafe_ids_rejected(self):
        data = json.loads((cm.ROOT / "cleargrasp_manifest.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            data["frames"][1] = data["frames"][0]
            cm.write_json(path, data)
            with self.assertRaises(ValueError):
                cm.read_manifest(path)

    def test_frozen_settings_have_pinned_weights(self):
        frozen = cm.settings()
        self.assertEqual((frozen["prompt"], frozen["dilation_radius"], frozen["box_threshold"],
                          frozen["text_threshold"]), ("glass", 3, .30, .25))
        self.assertEqual(len(frozen["detector_revision"]), 40)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifests").mkdir()
            frozen["box_threshold"] = .20
            cm.write_json(root / "manifests/transcg_52_protocol.json", dict(settings=frozen))
            with self.assertRaises(ValueError):
                cm.settings(root)

    def test_non_transcg_image_size_and_empty_prediction(self):
        for shape in [(11, 17), (720, 1280), (720, 1920)]:
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "mask.png"
                cm.save_prediction(path, np.zeros(shape, bool))
                self.assertFalse(cm.load_prediction(path, shape).any())
                with Image.open(path) as image:
                    self.assertEqual(image.mode, "L")
                    self.assertEqual(image.size, shape[::-1])

    def test_multichannel_wrong_size_and_nonbinary_predictions_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            for array in [np.zeros((5, 7, 3), np.uint8), np.zeros((7, 5), np.uint8),
                          np.full((5, 7), 128, np.uint8)]:
                Image.fromarray(array).save(path)
                with self.assertRaises(ValueError):
                    cm.load_prediction(path, (5, 7))

    def test_radius_three_reaches_three_not_seven_pixels(self):
        mask = np.zeros((15, 15), bool)
        mask[7, 7] = True
        grown = cm.dilate(mask)
        self.assertTrue(grown[7, 4] and grown[7, 10] and grown[4, 7] and grown[10, 7])
        self.assertFalse(grown[7, 3] or grown[3, 7] or grown[4, 4])
        self.assertTrue(grown[mask].all())
        self.assertFalse(cm.dilate(np.zeros_like(mask)).any())

    def test_scores_are_reference_based_not_detection_scores(self):
        reference = np.array([[1, 1], [0, 0]], bool)
        prediction = np.array([[1, 0], [1, 0]], bool)
        score = mask_scores(prediction, reference)
        self.assertAlmostEqual(score["iou"], 1 / 3)
        self.assertEqual(score["precision"], .5)
        self.assertEqual(score["recall"], .5)
        self.assertEqual(mask_scores(np.zeros_like(reference), reference),
                         dict(iou=0., precision=0., recall=0.))

    def test_split_averages_include_empty_predictions(self):
        rows = [dict(split="real-test", camera="d435", predicted_pixels=5, iou=1., precision=1., recall=1.),
                dict(split="real-test", camera="d435", predicted_pixels=0, iou=0., precision=0., recall=0.),
                dict(split="real-val", camera="d435", predicted_pixels=5, iou=.2, precision=.4, recall=.3)]
        summary = {(r["split"], r["camera"]): r for r in cm.summarize(rows)}
        self.assertEqual(summary[("real-test", "d435")]["iou"], .5)
        self.assertEqual(summary[("real-test", "d435")]["empty"], 1)
        self.assertEqual(summary[("real-val", "d435")]["frames"], 1)

    def test_changed_input_hash_fails_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = dict(split="real-test", camera="d415", id="000000007", sha256={})
            (root / "real-test/d415").mkdir(parents=True)
            for kind in cg.FILES:
                path = Path(cg.file_path(str(root), row, kind))
                if kind == "rgb":
                    Image.new("RGB", (17, 11)).save(path)
                elif kind == "mask":
                    Image.new("L", (17, 11)).save(path)
                else:
                    path.write_bytes(b"Depth bytes: only hashed for segmentation")
                row["sha256"][kind] = cm.sha256(path)
            with contextlib.redirect_stdout(io.StringIO()):
                inventory = cm.verify_inputs(root, [row])
            self.assertEqual(inventory[cg.frame_key(row)]["shape"], [11, 17])
            Path(cg.file_path(str(root), row, "mask")).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                cm.verify_inputs(root, [row])

    def test_generation_score_only_resume_and_tamper_detection(self):
        runner = cm.module("29_cleargrasp_masks")
        manifest = json.loads((cm.ROOT / "cleargrasp_manifest.json").read_text())
        selected = manifest["frames"][:2]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cm.write_json(root / "cleargrasp_manifest.json", manifest)
            for row in selected:
                folder = root / row["split"] / row["camera"]
                folder.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (17, 11)).save(cg.file_path(str(root), row, "rgb"))
                Image.new("L", (17, 11), 255).save(cg.file_path(str(root), row, "mask"))
            inputs = {cg.frame_key(row): dict(shape=[11, 17]) for row in selected}
            predictor = SimpleNamespace(predict=lambda image, args, *models: np.zeros((image.height, image.width), bool))
            diagnostic = SimpleNamespace(load_models=lambda frozen: ((None, None, None, None), dict(test_only=True)))
            argv = ["29_cleargrasp_masks.py", "--data-root", str(root), "--limit", "2"]
            with patch.object(cm, "ROOT", root), patch.object(cm, "verify_inputs", return_value=inputs), \
                    patch.object(cm, "module", side_effect=lambda name: predictor if name == "11_predict_masks" else diagnostic), \
                    patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                runner.main()
            target = root / "masks" / cm.OUTPUT_NAME / (cg.frame_key(selected[0]) + ".png")
            digest = cm.sha256(target)
            report = root / "results/predicted_masks" / cm.OUTPUT_NAME / "first_2"
            self.assertFalse(json.loads((report / "identity.json").read_text())["complete"])
            self.assertFalse(cm.load_prediction(target, (11, 17)).any())
            with patch.object(cm, "ROOT", root), patch.object(cm, "verify_inputs", return_value=inputs), \
                    patch.object(cm, "module", return_value=predictor) as model_access, \
                    patch("sys.argv", argv + ["--score-only"]), contextlib.redirect_stdout(io.StringIO()):
                runner.main()
                self.assertEqual(model_access.call_args_list[0].args, ("11_predict_masks",))
                self.assertEqual(model_access.call_count, 1)
            self.assertEqual(cm.sha256(target), digest)
            cm.save_prediction(target, np.ones((11, 17), bool))
            with patch.object(cm, "ROOT", root), patch.object(cm, "verify_inputs", return_value=inputs), \
                    patch("sys.argv", argv + ["--score-only"]), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "modified prediction"):
                    runner.main()

    def test_archive_paths_are_safe_and_manifest_has_1147_files(self):
        acquisition = cm.module("30_acquire_cleargrasp")
        self.assertEqual(len(acquisition.wanted_files(cm.ROOT / "cleargrasp_manifest.json")), 1147)
        self.assertEqual(acquisition.member_key("dataset/real-test/d415/000000007-mask.png"),
                         "real-test/d415/000000007-mask.png")
        self.assertIsNone(acquisition.member_key("../real-test/d415/file.png"))
        self.assertIsNone(acquisition.member_key("/real-test/d415/file.png"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "Archive differs"):
                archive = root / "wrong.tar"
                archive.write_bytes(b"wrong archive")
                acquisition.acquire(archive, root / "data", {"real-test/d415/frame.png": "0" * 64})

    def test_complete_model_cache_does_not_download(self):
        cache = cm.module("33_cache_mask_models")
        from unittest.mock import Mock
        download = Mock()
        with contextlib.redirect_stdout(io.StringIO()):
            cache.ensure_cache(cm.settings(), lambda: None, download)
        download.assert_not_called()

    def test_missing_model_cache_downloads_only_pinned_revisions(self):
        cache = cm.module("33_cache_mask_models")
        from unittest.mock import Mock
        probe = Mock(side_effect=[OSError("missing tokenizer configuration"), None])
        download = Mock()
        frozen = cm.settings()
        with contextlib.redirect_stdout(io.StringIO()):
            cache.ensure_cache(frozen, probe, download)
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(download.call_count, 2)
        for kind, call in zip(("detector", "segmenter"), download.call_args_list):
            self.assertEqual(call.kwargs["repo_id"], frozen[kind])
            self.assertEqual(call.kwargs["revision"], frozen[kind + "_revision"])
            self.assertFalse(call.kwargs["local_files_only"])

    def test_model_cache_failure_stops_instead_of_changing_settings(self):
        cache = cm.module("33_cache_mask_models")
        from unittest.mock import Mock
        probe = Mock(side_effect=OSError("still unavailable"))
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(OSError):
            cache.ensure_cache(cm.settings(), probe, Mock())


if __name__ == "__main__":
    unittest.main()
