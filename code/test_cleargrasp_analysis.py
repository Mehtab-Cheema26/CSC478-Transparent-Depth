"""Reject incomplete or incomparable frame/seed tables before analysis."""
import copy
import importlib.util
from pathlib import Path
import unittest
import pandas as pd

spec = importlib.util.spec_from_file_location("cg_analysis", Path(__file__).with_name("36_analyze_cleargrasp.py"))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class AnalysisChecks(unittest.TestCase):
    def setUp(self):
        self.frames = [dict(split="real-test", camera="d415", id="000000000")]
        key = "cg_real-test_d415_000000000"
        self.runs = {}
        for name, condition in (("F", "F"), ("Gp", "G:" + analysis.MASK), ("Go", "G:oracle")):
            identity = {field: "same" for field in analysis.SAME}
            identity.update(seeds=list(range(5)), conditions=[condition])
            rows = pd.DataFrame([dict(frame_key=key, seed=seed, condition=condition, mae=.01, rmse=.02,
                                     rel=.02, d105=.5, d110=.8, d125=1., cov=1., n=100) for seed in range(5)])
            self.runs[name] = (rows, identity, {key: dict(sensor="same")})

    def check(self):
        return analysis.check(self.runs, self.frames)

    def test_complete_shared_units(self):
        self.assertEqual(self.check(), "same")

    def test_wrong_seed_with_same_row_count(self):
        self.runs["Gp"][0].loc[0, "seed"] = 99
        with self.assertRaises(SystemExit): self.check()

    def test_foreign_frame_with_same_row_count(self):
        self.runs["Gp"][0].loc[0, "frame_key"] = "foreign"
        with self.assertRaises(SystemExit): self.check()

    def test_duplicate_unit(self):
        self.runs["Gp"][0].loc[0, "seed"] = 1
        with self.assertRaises(SystemExit): self.check()

    def test_nonfinite_secondary_metric(self):
        self.runs["Gp"][0].loc[0, "rmse"] = float("nan")
        with self.assertRaises(SystemExit): self.check()

    def test_scoring_pixel_mismatch(self):
        self.runs["Gp"][0].loc[0, "n"] = 99
        with self.assertRaises(SystemExit): self.check()

    def test_incomplete_output_coverage(self):
        self.runs["Gp"][0].loc[0, "cov"] = .9
        with self.assertRaises(SystemExit): self.check()

    def test_wrong_condition(self):
        self.runs["Gp"][0].loc[0, "condition"] = "F"
        with self.assertRaises(SystemExit): self.check()

    def test_input_or_source_mismatch(self):
        altered = copy.deepcopy(self.runs["Gp"][1])
        altered["code_sha256"] = "changed"
        self.runs["Gp"] = (self.runs["Gp"][0], altered, self.runs["Gp"][2])
        with self.assertRaises(SystemExit): self.check()


if __name__ == "__main__":
    unittest.main()
