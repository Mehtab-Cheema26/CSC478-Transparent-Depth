"""Shared mask-file interface (see README): masks/<name>/<scene>_<idx>_<cam>.png, full frame size, nonzero = glass."""
import os, numpy as np, cv2


def mask_path(mask_dir, r):
    return os.path.join(mask_dir, f"{r['scene']}_{r['idx']}_{r['cam']}.png")


def check_all_present(mask_dir, rows):
    """Fail before any model is loaded. A missing file must never silently become an empty or oracle mask."""
    if not os.path.isdir(mask_dir):
        raise SystemExit(f"mask dir not found: {mask_dir}")
    missing = [mask_path(mask_dir, r) for r in rows if not os.path.isfile(mask_path(mask_dir, r))]
    if missing:
        raise SystemExit(f"{len(missing)}/{len(rows)} masks missing, e.g. {missing[0]}")


def load_mask(mask_dir, r, shape):
    """Bool mask. An all-zero file is legitimate (the segmenter found nothing); a wrong size is an error."""
    path = mask_path(mask_dir, r)
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise ValueError(f"unreadable mask: {path}")
    if m.ndim != 2:
        raise ValueError(f"mask must be single-channel, got {m.shape}: {path}")
    if m.shape != shape:
        raise ValueError(f"mask is {m.shape}, frame is {shape}: {path}")
    return m > 0


def mask_scores(pred, gt):
    tp = float((pred & gt).sum()); p = float(pred.sum()); g = float(gt.sum()); union = p + g - tp
    return dict(iou=tp / union if union else 1.0, precision=tp / p if p else 0.0, recall=tp / g if g else 0.0)
