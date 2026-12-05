"""Offline checks for the supplementary prior diagnostics and declared timing sample."""
import unittest
import numpy as np
import cleargrasp_masks as cm
from prior_checks import geometry_diagnostics


class FinalChecksTest(unittest.TestCase):
    def test_affine_prior_recovers_shape_but_is_explicitly_reference_fitted(self):
        reference = np.arange(1, 13, dtype=float).reshape(3, 4)
        prior = (reference - .5) / 3
        result = geometry_diagnostics(prior, reference, np.ones((3, 4), bool))
        self.assertAlmostEqual(result["fitted_scale"], 3.)
        self.assertAlmostEqual(result["fitted_offset_m"], .5)
        self.assertLess(result["reference_affine_mae_m"], 1e-12)
        self.assertAlmostEqual(result["spearman"], 1.)
        self.assertGreater(result["reference_constant_mae_m"], 0.)

    def test_flat_reference_cannot_prove_geometry(self):
        prior = np.arange(12, dtype=float).reshape(3, 4)
        result = geometry_diagnostics(prior, np.ones((3, 4)), np.ones((3, 4), bool))
        self.assertIsNone(result["spearman"])
        self.assertTrue(result["reference_constant"])
        self.assertEqual(result["reference_constant_mae_m"], 0.)

    def test_constant_prior_is_flagged(self):
        reference = np.arange(1, 13, dtype=float).reshape(3, 4)
        result = geometry_diagnostics(np.ones((3, 4)), reference, np.ones((3, 4), bool))
        self.assertTrue(result["prior_constant"])
        self.assertIsNone(result["spearman"])
        self.assertEqual(result["reference_affine_mae_m"], result["reference_constant_mae_m"])

    def test_reversed_geometry_is_flagged(self):
        reference = np.arange(1, 13, dtype=float).reshape(3, 4)
        result = geometry_diagnostics(20 - reference, reference, np.ones((3, 4), bool))
        self.assertTrue(result["negative_scale"])
        self.assertAlmostEqual(result["spearman"], -1.)

    def test_only_finite_valid_reference_region_is_used(self):
        prior = np.array([[1., 2., np.nan], [9., 10., 11.]])
        reference = np.array([[3., 5., 8.], [0., 900., 1000.]])
        region = np.array([[1, 1, 1], [1, 0, 0]], bool)
        result = geometry_diagnostics(prior, reference, region)
        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["fitted_scale"], 2.)

    def test_timing_frames_cover_both_cameras_and_known_failure_cases(self):
        runner = cm.module("31_time_pipeline")
        rows = runner.smoke_frames()
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(r["cam"] == 1 for r in rows), 2)
        self.assertIn(dict(scene=98, idx=0, cam=1), rows)
        self.assertIn(dict(scene=41, idx=216, cam=2), rows)


if __name__ == "__main__":
    unittest.main()
