"""Offline safeguards for corrected decoding, timing coverage and summary arithmetic."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import anchord_control as ac
import cleargrasp_masks as cm
import metric_timing as mt

ROOT = Path(__file__).resolve().parents[1]


class MetricTimingTests(unittest.TestCase):
    def records(self):
        return [dict(**f,repeat=r,grounding="global",read_s=.001,mask_s=.01,da3_s=.02,grounding_s=.03,pipeline_s=.07,
                     foreground_pixels=100,changed_mask_pixels=0,prior_matches_original=True,depth_divisor=1000. if f["cam"]==1 else 4000.,
                     output_finite_positive_pixels=720*1280) for r in range(3) for f in mt.frames(ROOT)]

    def test_fixed_frames_cover_both_cameras_and_empty_cases(self):
        self.assertEqual([tuple(r.values()) for r in mt.frames(ROOT)],list(mt.KEYS))

    def test_encoded_l515_sensor_uses_four_thousand(self):
        raw = np.array([[2320,0],[4000,8000]],np.uint16)
        corrected,record = mt.sensor_fingerprint(raw,2)
        np.testing.assert_array_equal(corrected,np.array([[.58,0],[1.,2.]],np.float32))
        self.assertEqual(record["depth_divisor"],4000.)
        self.assertEqual(record["corrected_sensor_sha256"],ac.describe_input("corrected_sensor",corrected)["corrected_sensor_sha256"])

    def test_d435_decoding_and_zeros_are_preserved(self):
        corrected,record = mt.sensor_fingerprint(np.array([[1000,0,2000]],np.uint16),1)
        np.testing.assert_array_equal(corrected,np.array([[1,0,2]],np.float32))
        self.assertEqual(record["depth_divisor"],1000.)

    def test_reconverted_float_depth_is_rejected(self):
        with self.assertRaises(ValueError): mt.sensor_fingerprint(np.ones((2,2),np.float32),2)

    def test_exact_three_repetition_coverage(self):
        mt.validate_rows(self.records(),mt.frames(ROOT),"global")
        for bad in (self.records()[:-1],self.records()[:-1]+[self.records()[0]]):
            with self.assertRaises(ValueError): mt.validate_rows(bad,mt.frames(ROOT),"global")

    def test_legacy_l515_divisor_is_rejected(self):
        rows = self.records()
        rows[1]["depth_divisor"] = 1000.
        with self.assertRaises(ValueError): mt.validate_rows(rows,mt.frames(ROOT),"global")

    def test_nonfinite_or_impossible_stage_timing_is_rejected(self):
        for value in (float('nan'),float('inf'),-1.,1.):
            rows = self.records()
            rows[0]["mask_s"] = value
            with self.assertRaises(ValueError): mt.validate_rows(rows,mt.frames(ROOT),"global")

    def test_changed_predictions_are_not_silently_benchmarked(self):
        for field,value in (("changed_mask_pixels",1),("prior_matches_original",False)):
            rows = self.records()
            rows[0][field] = value
            with self.assertRaises(ValueError): mt.validate_rows(rows,mt.frames(ROOT),"global")

    def test_different_grounding_variant_cannot_be_pooled(self):
        rows = self.records()
        rows[0]["grounding"] = "anchord"
        with self.assertRaises(ValueError): mt.validate_rows(rows,mt.frames(ROOT),"global")

    def test_summary_is_from_measured_rows(self):
        rows = self.records()
        rows[-1]["pipeline_s"] = .19
        summary = mt.summarize(rows)
        self.assertAlmostEqual(summary["pipeline_s"]["mean"],.08)
        self.assertAlmostEqual(summary["pipeline_s"]["median"],.07)
        self.assertEqual(summary["pipeline_s"]["maximum"],.19)

    def test_output_names_cannot_escape_new_namespace(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("", "../old", "/tmp", "a/b"):
                with self.assertRaises(ValueError): mt.output_path(root,name)
            self.assertEqual(mt.output_path(root,"timing_v1"),Path(root)/"results/pipeline_timing_metric_v1/timing_v1")

    def test_csv_false_flag_is_not_coerced_to_true(self):
        import csv
        verifier = cm.module("45_verify_metric_timing")
        row = self.records()[0]
        row["prior_matches_original"] = False
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"rows.csv"
            with path.open("w",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            loaded = verifier.load_rows(path)
            self.assertIs(loaded[0]["prior_matches_original"],False)


if __name__=="__main__":
    unittest.main()
