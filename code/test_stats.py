"""Checks for the bootstrap and the mask interface. Run: python test_stats.py"""
import tempfile, numpy as np, cv2
from stats import scene_bootstrap
from maskio import load_mask, check_all_present, mask_scores, mask_path

# constant data: the interval collapses onto the value
assert scene_bootstrap([2.0] * 20, np.repeat(range(5), 4)) == (2.0, 2.0, 2.0, 5)
# all variation is BETWEEN scenes: the clustered interval must be far wider than a frame-level one
v = np.repeat([0.0, 1.0, 2.0, 3.0, 4.0], 40); s = np.repeat(range(5), 40)
_, lo, hi, _ = scene_bootstrap(v, s); _, lo2, hi2, _ = scene_bootstrap(v, np.arange(v.size))
assert (hi - lo) > 3 * (hi2 - lo2)
# one scene: no interval rather than a fake one
assert np.isnan(scene_bootstrap([1.0, 2.0], [7, 7])[1])

d = tempfile.mkdtemp(); r = dict(scene=1, idx=2, cam=1)
try:
    check_all_present(d, [r]); raise AssertionError("missing mask was accepted")
except SystemExit:
    pass
cv2.imwrite(mask_path(d, r), np.zeros((4, 6), np.uint8))
assert not load_mask(d, r, (4, 6)).any()
try:
    load_mask(d, r, (8, 6)); raise AssertionError("wrong size was accepted")
except ValueError:
    pass
a = np.array([[1, 1, 0, 0]], bool); b = np.array([[0, 1, 1, 0]], bool); sc = mask_scores(a, b)
assert abs(sc["iou"] - 1 / 3) < 1e-9 and sc["precision"] == 0.5 and sc["recall"] == 0.5
print("all checks passed")
