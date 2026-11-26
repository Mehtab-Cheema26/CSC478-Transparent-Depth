"""Mask-quality study: write ground-truth masks eroded / dilated by several pixel radii (at 1280x720).
Also writes masks/gt (unchanged copy), used to check that --mask-dir reproduces the oracle run.
Usage: python 09_make_perturbed_masks.py [radius ...]   default 3 7 15"""
import json, os, sys, numpy as np, cv2
from common import *
from maskio import mask_path, mask_scores

radii = [int(x) for x in sys.argv[1:]] or [3, 7, 15]
rows = json.load(open(os.path.join(ROOT, "manifest.json")))
conds = {"gt": (None, 0)}
for k in radii:
    conds[f"gt_erode{k}"] = (cv2.erode, k)
    conds[f"gt_dilate{k}"] = (cv2.dilate, k)
stats = {n: [] for n in conds}
for r in rows:
    gt = load_frame(r["scene"], r["idx"], r["cam"])["mask"]
    for name, (op, k) in conds.items():
        m = gt.astype(np.uint8)
        if op is not None:
            m = op(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        d = os.path.join(ROOT, "masks", name); os.makedirs(d, exist_ok=True)
        if not cv2.imwrite(mask_path(d, r), m * 255):
            raise IOError(mask_path(d, r))
        stats[name].append((mask_scores(m > 0, gt)["iou"], int(not m.any())))
for name, s in stats.items():
    print(f"{name:12s} mean IoU {np.mean([a for a, _ in s]):.3f}  empty masks {sum(b for _, b in s)}/{len(s)}")
