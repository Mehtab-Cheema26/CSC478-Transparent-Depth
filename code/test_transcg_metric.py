"""Known physical-distance checks for the unit correction and backprojection."""
import unittest
import numpy as np
from transcg_metric import backproject, decode_depth


class MetricTests(unittest.TestCase):
    def test_one_metre_encoding_differs_by_camera(self):
        np.testing.assert_array_equal(decode_depth(np.array([[0, 1000]], np.uint16), 1), [[0., 1.]])
        np.testing.assert_array_equal(decode_depth(np.array([[0, 4000]], np.uint16), 2), [[0., 1.]])

    def test_verified_l515_sample_uses_quarter_mm_ticks(self):
        self.assertAlmostEqual(float(decode_depth(np.array([[2320]], np.uint16), 2)[0, 0]), .58, places=6)

    def test_d435_matches_historical_conversion(self):
        raw = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        np.testing.assert_array_equal(decode_depth(raw, 1), raw.astype(np.float32)/1000.)

    def test_rejects_double_conversion_and_unknown_camera(self):
        for raw, camera in ((np.ones((2,2), np.float32), 2), (np.ones((2,2), np.uint16), 3),
                            (np.ones((2,2), np.uint16), True)):
            with self.assertRaises(ValueError): decode_depth(raw, camera)

    def test_known_pixel_backprojects_to_known_distance(self):
        depth = np.zeros((3,3), np.float32)
        depth[1,2] = 1.
        k = np.array([[2,0,1],[0,2,1],[0,0,1]], float)
        xyz, vu = backproject(depth, k)
        np.testing.assert_allclose(xyz, [[.5,0.,1.]])
        np.testing.assert_array_equal(vu, [[1,2]])

    def test_invalid_depth_and_outside_region_are_excluded(self):
        depth = np.array([[np.nan, 0],[-1, 2]], np.float32)
        xyz, vu = backproject(depth, np.eye(3), region=np.array([[True,True],[True,False]]))
        self.assertEqual(xyz.shape, (0,3))

    def test_requires_float_metres_and_valid_calibration(self):
        with self.assertRaises(ValueError): backproject(np.ones((2,2), np.uint16), np.eye(3))
        with self.assertRaises(ValueError): backproject(np.ones((2,2), np.float32), np.zeros((3,3)))


if __name__ == "__main__":
    unittest.main()
