"""Offline scientific guards for the corrected L515 pilot."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import anchord_control as ac
from common import metrics
from metric_run_support import keep_npz
import metric_pilot_support as support

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("corrected_pilot_analysis", Path(__file__).with_name("42_analyze_transcg_metric_pilot.py"))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class SelectionAndAnalysisTests(unittest.TestCase):
    def test_original_l515_selection_is_exact(self):
        frames = support.pilot_frames(ROOT)
        self.assertEqual(len(frames), 76)
        self.assertEqual({r["cam"] for r in frames}, {2})
        self.assertEqual(len({r["scene"] for r in frames}), 13)
        self.assertEqual(len(support.expected_units(frames)), 1520)

    def test_foreign_frame_cannot_replace_a_missing_frame(self):
        frames = support.pilot_frames(ROOT)
        rows = [dict(scene=s, idx=i, cam=c, seed=seed, condition=condition)
                for s, i, c, seed, condition in support.expected_units(frames)]
        support.validate_unit_set(rows, frames)
        rows[0]["scene"] = 999
        with self.assertRaises(ValueError): support.validate_unit_set(rows, frames)

    def test_missing_or_duplicate_seed_is_not_analyzed(self):
        frames = support.pilot_frames(ROOT)
        rows = [dict(scene=s, idx=i, cam=c, seed=seed, condition=condition)
                for s, i, c, seed, condition in support.expected_units(frames)]
        for bad in (rows[:-1], rows[:-1] + [rows[0]]):
            with self.assertRaises(ValueError): support.validate_unit_set(bad, frames)
        support.validate_unit_set(rows[:7], frames, complete=False)

    def test_old_or_smoke_identity_is_not_a_pilot(self):
        with self.assertRaises(ValueError):
            analysis.validate_identity(json.loads((ROOT / "results/anchord_pilot_v1/identity.json").read_text()),
                                       support.pilot_frames(ROOT))

    def test_output_scope_and_partial_ledger_preserve_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("", "../../old", str(Path(folder).resolve() / "outside")):
                with self.assertRaises(ValueError): support.output_path(folder, name)
            path = Path(folder) / "rows.jsonl"
            path.write_bytes(b'{"scene":41')
            before = path.read_bytes()
            with self.assertRaises(ValueError): support.read_rows(path)
            self.assertEqual(path.read_bytes(), before)

    def test_failed_or_incomplete_smoke_blocks_long_run(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for report in (dict(passed=False), dict(passed=True, kind="corrected_metric_smoke_v1", calls=24),
                           dict(passed=True, kind="corrected_metric_smoke_v1", calls=72, checks=[])):
                (path / "report.json").write_text(json.dumps(report))
                with self.assertRaises(ValueError): support.validate_smoke(ROOT, path)

    def test_shared_key_is_verified_independently(self):
        rows = [dict(scene=41, idx=216, cam=2, seed=0, condition=c, key=[11, 22]) for c in support.CONDITIONS]
        with patch.object(ac, "frame_key", return_value=np.asarray([11, 22], np.uint32)):
            analysis.check_keys(rows)
            rows[-1]["key"] = [11, 23]
            with self.assertRaises(ValueError): analysis.check_keys(rows)

    def test_bootstrap_averages_seeds_before_scene_resampling(self):
        old = analysis.load_analysis()
        index = __import__('pandas').MultiIndex.from_tuples([(41, 1, 2), (42, 2, 2)], names=old.FRAME)
        table = __import__('pandas').DataFrame([[0., 2., 4., 6., 8.], [10., 12., 14., 16., 18.]], index=index)
        result = old.summarize(table)
        self.assertEqual(result["frames"], 2)
        self.assertEqual(result["scenes"], 2)
        self.assertEqual(result["seeds"], 5)
        self.assertEqual(result["mean"], 9.)


class SavedArrayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.truth = np.full((720, 1280), .5, np.float32)
        self.mask = np.zeros(self.truth.shape, bool)
        self.mask[10:20, 20:30] = True

    def make_row(self, condition="F", empty=False):
        predicted = np.zeros_like(self.mask) if empty else self.mask
        bundle_hash = keep_npz(self.folder / "frames/one.npz", sensor_m=self.truth, reference_m=self.truth,
                               reference_mask=self.mask, predicted_mask=predicted, unexpanded_mask=predicted,
                               relative_prior=self.truth)
        depth = self.truth.astype(np.float64)
        path = "depth/" + condition.replace(":", "-") + ".npz"
        depth_hash = keep_npz(self.folder / path, **support.depth_payload(depth))
        _, name = ac.parse_condition(condition)
        actual_mask = None if name is None else self.mask if name == "oracle" else predicted
        sensor = ac.sensor_input(self.truth, actual_mask)
        return dict(scene=41, idx=216, cam=2, seed=0, condition=condition, key=[1, 2], init_s=1., init_b=0.,
                    **metrics(depth, self.truth, self.mask), cov=1., mask_pixels=0 if actual_mask is None else int(actual_mask.sum()),
                    **ac.describe_input("sensor", sensor), **ac.describe_input("mde", self.truth),
                    input_bundle="frames/one.npz", input_bundle_sha256=bundle_hash,
                    depth_file=path, depth_file_sha256=depth_hash)

    def test_lossless_depth_roundtrip_preserves_float_bits(self):
        rng = np.random.default_rng(0)
        for dtype in (np.float32, np.float64):
            depth = rng.uniform(.1, 4., self.truth.shape).astype(dtype)
            depth[0, :3] = [np.nan, np.inf, -0.]
            path = self.folder / (np.dtype(dtype).name + ".npz")
            keep_npz(path, **support.depth_payload(depth))
            # An output written just before a killed ledger append must resume too.
            before = ac.digest_file(path)
            keep_npz(path, **support.depth_payload(depth))
            self.assertEqual(ac.digest_file(path), before)
            restored = support.read_depth(path)
            self.assertEqual(restored.dtype, depth.dtype)
            self.assertEqual(restored.tobytes(), depth.tobytes())

    def test_actual_inputs_and_all_mask_variants_are_recomputed(self):
        for condition in support.CONDITIONS:
            row = self.make_row(condition)
            support.verify_row(self.folder, row)

    def test_modified_score_or_saved_input_is_rejected(self):
        row = self.make_row()
        row["mae"] = .1
        with self.assertRaises(ValueError): support.verify_row(self.folder, row)
        row["mae"] = 0.
        with (self.folder / row["depth_file"]).open("ab") as stream: stream.write(b'changed')
        with self.assertRaises(ValueError): support.verify_row(self.folder, row)

    def test_empty_mask_checks_both_variants_without_relaxation(self):
        rows = [self.make_row("F", empty=True),
                self.make_row("G:" + support.MASK_NAMES[0], empty=True),
                self.make_row("G:" + support.MASK_NAMES[1], empty=True)]
        result = analysis.empty_controls(self.folder, rows)
        self.assertTrue(result["passed"])
        self.assertEqual(result["pairs"], 2)
        rows[-1]["init_b"] = .01
        self.assertFalse(analysis.empty_controls(self.folder, rows)["passed"])

    def test_deterministic_methods_use_corrected_metres(self):
        # All sensor pixels are .5 m; no method can inherit the historical 2 m target.
        y, x = np.indices(self.truth.shape)
        prior = (1. + x / 1000. + y / 2000.).astype(np.float32)
        with patch.object(analysis, "geometry_diagnostics", return_value=dict(spearman=0.)):
            rows, diagnostic = analysis.deterministic_frame(dict(scene=41, idx=216, cam=2),
                dict(sensor_m=self.truth, reference_m=self.truth, relative_prior=prior,
                     reference_mask=self.mask, predicted_mask=self.mask, unexpanded_mask=self.mask))
        self.assertEqual(len(rows), 21)
        self.assertEqual({r["method"] for r in rows}, {"A", "B", "C", "C2", "D", "E0", "E"})
        self.assertLess(max(r["mae"] for r in rows), 1e-6)
        self.assertEqual(diagnostic["sensor_all_cov"], 1.)

    def test_zero_coverage_is_retained_and_not_reported_as_zero_error(self):
        result = analysis.score(np.full_like(self.truth, np.nan), self.truth, self.mask)
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["cov"], 0.)
        self.assertIsNone(result["mae"])

    def test_equal_pixel_counts_do_not_hide_different_scored_pixels(self):
        first = self.truth.copy()
        second = self.truth.copy()
        first[10, 20], second[10, 21] = np.nan, np.nan
        a, b = analysis.score(first, self.truth, self.mask), analysis.score(second, self.truth, self.mask)
        self.assertEqual(a["n"], b["n"])
        self.assertNotEqual(a["scored_support_sha256"], b["scored_support_sha256"])


if __name__ == "__main__":
    unittest.main()
