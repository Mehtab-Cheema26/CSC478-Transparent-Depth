"""Offline DINO/SAM trace checks with fake models; no Torch, weights or GPU needed."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

import cv2
import numpy as np
from PIL import Image
from mask_trace import MaskTrace, outcome


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


predictor = module("11_predict_masks")
diagnostic = module("19_diagnose_masks")
ROOT = Path(__file__).resolve().parent.parent


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value

    def tolist(self):
        return self.value.tolist()


class Batch(dict):
    input_ids = None

    def to(self, device):
        return self


class DetectorProcessor:
    def __init__(self, boxes):
        self.boxes = boxes

    def __call__(self, **kwargs):
        assert kwargs["text"] == "glass."
        return Batch()

    def post_process_grounded_object_detection(self, outputs, input_ids, **kwargs):
        assert kwargs["threshold"] == .3 and kwargs["text_threshold"] == .25
        return [dict(boxes=Tensor(self.boxes), scores=Tensor(np.full(len(self.boxes), .8)), text_labels=["glass"] * len(self.boxes))]


class SamProcessor:
    def __call__(self, images, input_boxes, **kwargs):
        return Batch(boxes=input_boxes, original_sizes=Tensor([[images.height, images.width]]))

    def post_process_masks(self, masks, sizes):
        return [Tensor(masks.value[0] > 0)]


class Sam:
    def __init__(self, empty):
        self.empty = empty
        self.calls = 0
        self.offset = 0

    def __call__(self, boxes, original_sizes, multimask_output):
        assert multimask_output is False
        self.calls += 1
        count = len(boxes[0])
        height, width = original_sizes.value[0]
        logits = np.full((1, count, 1, height, width), -1, dtype=np.float32)
        if not self.empty:
            for i in range(count):
                logits[0, i, 0, 0, 0] = 1
                logits[0, i, 0, 1, (self.offset + i) % width] = 1
        self.offset += count
        return SimpleNamespace(pred_masks=Tensor(logits), iou_scores=Tensor(np.full((1, count, 1), .9)))


def run_prediction(image, boxes, empty, trace=None):
    processor = DetectorProcessor(boxes)
    # Match real DINO output: finite text scores followed by -inf padding.
    logits = np.full((1, max(1, len(boxes)), 256), -np.inf, dtype=np.float32)
    logits[..., :4] = -2
    detector = lambda **kwargs: SimpleNamespace(logits=Tensor(logits))
    sam = Sam(empty)
    args = SimpleNamespace(prompt="glass", device="cpu", box_threshold=.3, text_threshold=.25)
    with patch.dict(sys.modules, {"torch": SimpleNamespace(inference_mode=contextlib.nullcontext)}):
        mask = predictor.predict(image, args, processor, detector, SamProcessor(), sam, trace=trace)
    return mask, sam.calls


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = Image.new("RGB", (32, 24), "white")
        self.reference = np.ones((24, 32), bool)
        self.zero = np.zeros((24, 32), bool)

    def test_no_detector_boxes_never_calls_sam(self):
        trace = MaskTrace(self.root / "none", self.image)
        mask, calls = run_prediction(self.image, [], False, trace)
        record = trace.finish(mask, self.reference, self.zero, 3)
        self.assertEqual(calls, 0)
        self.assertEqual(record["stage_outcome"], "no_retained_dino_boxes")
        self.assertTrue(record["historical_mask_reproduced"])
        self.assertEqual(json.loads((trace.folder / "sam_boxes.json").read_text()), [])

    def test_detected_boxes_with_empty_sam_masks_have_distinct_outcome(self):
        trace = MaskTrace(self.root / "sam_empty", self.image)
        mask, calls = run_prediction(self.image, [[1, 1, 10, 10], [2, 2, 12, 12]], True, trace)
        record = trace.finish(mask, self.reference, self.zero, 3)
        self.assertEqual(calls, 1)
        self.assertEqual(record["stage_outcome"], "boxes_but_no_sam_foreground")
        self.assertEqual(record["empty_sam_boxes"], 2)
        self.assertEqual(len(list(trace.folder.glob("sam_box_*.png"))), 2)
        self.assertTrue(all(row["logit_max"] < 0 for row in trace.sam_boxes))

    def test_chunk_mapping_and_observer_preserve_the_production_union(self):
        boxes = [[1, 1, 10, 10] for _ in range(9)]
        trace = MaskTrace(self.root / "chunks", self.image)
        actual, calls = run_prediction(self.image, boxes, False, trace)
        unobserved, _ = run_prediction(self.image, boxes, False)
        np.testing.assert_array_equal(actual, unobserved)
        self.assertEqual(calls, 2)
        self.assertEqual([row["box_index"] for row in trace.sam_boxes], list(range(9)))
        self.assertEqual(int(actual.sum()), 10)  # Shared pixel plus nine distinct pixels.
        record = trace.finish(actual, self.reference, self.zero, 3)
        self.assertEqual(record["stage_outcome"], "nonempty_prediction")
        self.assertFalse(record["historical_mask_reproduced"])

    def test_missing_sam_events_are_errors_not_empty_predictions(self):
        trace = MaskTrace(self.root / "incomplete", self.image)
        trace("detector", dict(boxes=[[1, 1, 2, 2]], detections=dict(scores=Tensor([.8])), outputs=SimpleNamespace()))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            trace.finish(self.zero, self.reference, self.zero, 3)

    def test_nonfinite_logits_are_errors_not_empty_predictions(self):
        for index, invalid in enumerate((np.nan, np.inf)):
            with self.subTest(invalid=invalid):
                trace = MaskTrace(self.root / f"invalid_{index}", self.image)
                with self.assertRaisesRegex(ValueError, "Nonfinite detector"):
                    trace("detector", dict(boxes=[], detections=dict(scores=Tensor([])),
                          outputs=SimpleNamespace(logits=Tensor([[[invalid, -np.inf]]]))))

    def test_padded_detector_logits_have_zero_probability_and_valid_json(self):
        trace = MaskTrace(self.root / "padded", self.image)
        logits = [[[0, -np.inf, -2], [-np.inf, -np.inf, -np.inf]]]
        trace("detector", dict(boxes=[], detections=dict(scores=Tensor([])),
              outputs=SimpleNamespace(logits=Tensor(logits))))
        saved = json.loads((trace.folder / "detector.json").read_text())
        self.assertEqual(saved["negative_infinity_token_logits"], 4)
        self.assertEqual(saved["queries_without_finite_token_logits"], 1)
        self.assertEqual([row["max_token_score"] for row in saved["top_raw_queries"]], [.5, 0])

    def test_text_labels_do_not_access_deprecated_labels_fallback(self):
        class Detections(dict):
            def get(self, key, default=None):
                if key == "labels":
                    raise AssertionError("Deprecated labels accessed despite text_labels")
                return super().get(key, default)

        trace = MaskTrace(self.root / "labels", self.image)
        trace("detector", dict(boxes=[[1, 1, 2, 2]],
              detections=Detections(scores=Tensor([.8]), text_labels=["glass"]), outputs=SimpleNamespace()))
        self.assertEqual(trace.detector["retained_boxes"][0]["label"], "glass")


class PreflightTests(unittest.TestCase):
    def test_active_gpu_job_is_left_alone_and_blocks_model_loading(self):
        with patch.object(diagnostic.subprocess, "run", return_value=SimpleNamespace(stdout="123456, python\n")):
            with self.assertRaisesRegex(RuntimeError, "already active"):
                diagnostic.check_gpu_idle()

    def test_gpu_process_check_allows_only_current_process(self):
        with patch.object(diagnostic.subprocess, "run", return_value=SimpleNamespace(stdout=f"{os.getpid()}, python\n")):
            diagnostic.check_gpu_idle()

    def test_pilot_only_case_sets_have_four_and_sixteen_unique_frames(self):
        for all_empty, count in ((False, 4), (True, 16)):
            rows = diagnostic.choose_cases(ROOT, all_empty)
            self.assertEqual(len(rows), count)
            self.assertEqual(len({(row["scene"], row["idx"], row["cam"]) for row in rows}), count)

    def test_changed_source_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rgb.png"
            data = b"original input"
            path.write_bytes(data)
            receipt = dict(size=len(data), zip_crc32=f"{zlib.crc32(data):08x}")
            diagnostic.check_source(path, receipt)
            path.write_bytes(b"changed input!")
            with self.assertRaisesRegex(ValueError, "differs"):
                diagnostic.check_source(path, receipt)

    def test_output_folders_cannot_escape_or_replace_existing_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "safe single"):
                diagnostic.output_folder(root, "../../masks")
            folder = diagnostic.output_folder(root, "trial")
            marker = folder / "marker.txt"
            marker.write_text("preserved")
            with self.assertRaises(FileExistsError):
                diagnostic.output_folder(root, "trial")
            self.assertEqual(marker.read_text(), "preserved")


class DriverTests(unittest.TestCase):
    def run_driver(self, fail=False):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        protocol_path = root / diagnostic.PROTOCOL_PATH
        protocol_path.parent.mkdir(parents=True)
        protocol_path.write_bytes((ROOT / diagnostic.PROTOCOL_PATH).read_bytes())
        rgb, reference, saved = [root / name for name in ("rgb.png", "reference.png", "saved.png")]
        Image.new("RGB", (1280, 720), "white").save(rgb)
        cv2.imwrite(str(reference), np.ones((720, 1280), np.uint8) * 255)
        cv2.imwrite(str(saved), np.zeros((720, 1280), np.uint8))
        original = saved.read_bytes()
        frame = dict(scene=98, idx=0, cam=1)
        sources = [dict(frame=frame, rgb=rgb, reference=reference, saved=saved,
                        rgb_sha256="fixture", reference_sha256="fixture")]
        verification = unittest.mock.Mock()
        modules = lambda name: SimpleNamespace(verify=verification) if name == "18_verify_mask_handoff" else predictor
        detector = lambda **kwargs: SimpleNamespace(logits=Tensor(np.full((1, 1, 4), -2)))
        models = (DetectorProcessor([]), detector, SamProcessor(), Sam(False))
        with patch.object(diagnostic, "ROOT", root), patch.object(diagnostic, "choose_cases", return_value=[frame]), \
                patch.object(diagnostic, "inputs_for", return_value=sources), patch.object(diagnostic, "module", side_effect=modules), \
                patch.object(diagnostic, "load_models", side_effect=RuntimeError("synthetic backend error") if fail else None,
                             return_value=(models, {"backend": "fake"})), \
                patch.object(sys, "argv", ["diagnostic", "--run-name", "smoke"]), \
                patch.dict(sys.modules, {"torch": SimpleNamespace(inference_mode=contextlib.nullcontext)}), \
                contextlib.redirect_stdout(__import__("io").StringIO()):
            if fail:
                with self.assertRaisesRegex(RuntimeError, "synthetic backend"):
                    diagnostic.main()
            else:
                diagnostic.main()
        self.assertEqual(saved.read_bytes(), original)
        return root / "diagnostics/mask_pipeline/smoke", verification

    def test_complete_driver_saves_evidence_and_preserves_saved_mask(self):
        folder, verification = self.run_driver()
        result = json.loads((folder / "run.json").read_text())
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["completed"][0]["stage_outcome"], "no_retained_dino_boxes")
        self.assertTrue(result["completed"][0]["historical_mask_reproduced"])
        self.assertTrue((folder / "summary.csv").is_file())
        self.assertTrue((folder / "SUMMARY.md").is_file())
        self.assertEqual(verification.call_count, 2)

    def test_backend_failure_is_saved_as_failure_not_empty_prediction(self):
        folder, _ = self.run_driver(fail=True)
        result = json.loads((folder / "run.json").read_text())
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["completed"], [])
        self.assertIn("synthetic backend", result["error"])
        self.assertFalse((folder / "SUMMARY.md").exists())


if __name__ == "__main__":
    unittest.main()
