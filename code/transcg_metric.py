"""Camera-specific TransCG metric decoding, separate from the historical loader.

Do not substitute this into old result identities or overwrite their outputs.
Any corrected inference run must record this source and its unit convention.
"""
from pathlib import Path
import numpy as np

DEPTH_UNITS_PER_METRE = {1: 1000.0, 2: 4000.0}


def decode_depth(raw, camera):
    """Convert one released uint16 PNG array to float32 metres; zero stays zero."""
    if type(camera) is not int or camera not in DEPTH_UNITS_PER_METRE:
        raise ValueError("TransCG camera must be integer 1 (D435) or 2 (L515)")
    raw = np.asarray(raw)
    if raw.dtype != np.uint16 or raw.ndim != 2:
        raise ValueError("Expected a released two-dimensional uint16 depth PNG, not preconverted depth")
    return raw.astype(np.float32) / DEPTH_UNITS_PER_METRE[camera]


def load_frame(data_roots, scene, idx, cam):
    import cv2
    folders = [Path(root) / f"scene{scene}" / str(idx) for root in data_roots]
    found = [path for path in folders if path.is_dir()]
    if not found:
        raise FileNotFoundError(f"No TransCG scene/viewpoint at {folders}")
    folder = found[0]
    paths = {name: folder / f"{stem}{cam}{suffix}.png" for name, stem, suffix in
             (("rgb", "rgb", ""), ("sen", "depth", ""), ("gt", "depth", "-gt"), ("mask", "depth", "-gt-mask"))}
    arrays = {name: cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for name, path in paths.items()}
    if any(value is None for value in arrays.values()):
        raise ValueError(f"Missing/unreadable TransCG frame at {folder}")
    shape = arrays["sen"].shape
    if shape != (720, 1280) or any(value.shape[:2] != shape for value in arrays.values()):
        raise ValueError("Expected aligned full-resolution 1280 by 720 inputs")
    if arrays["rgb"].ndim != 3 or arrays["rgb"].shape[2] != 3 or arrays["mask"].ndim != 2:
        raise ValueError("Expected colour RGB input and a single-channel reference mask")
    return dict(rgb=cv2.cvtColor(arrays["rgb"], cv2.COLOR_BGR2RGB),
                sen=decode_depth(arrays["sen"], cam), gt=decode_depth(arrays["gt"], cam), mask=arrays["mask"] > 0)


def backproject(depth_m, intrinsics, region=None, stride=1):
    """Return XYZ metres and corresponding (v,u), with x right/y down/z forward."""
    depth = np.asarray(depth_m)
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if depth.ndim != 2 or not np.issubdtype(depth.dtype, np.floating):
        raise ValueError("Expected a floating-point depth map already in metres")
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.allclose(matrix[2], [0, 0, 1]):
        raise ValueError("Invalid pinhole intrinsic matrix")
    if matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or matrix[0, 1] != 0 or matrix[1, 0] != 0:
        raise ValueError("Expected positive focal lengths and zero skew")
    if type(stride) is not int or stride < 1:
        raise ValueError("Stride must be a positive integer")
    keep = np.isfinite(depth) & (depth > 0)
    if region is not None:
        region = np.asarray(region)
        if region.dtype != bool or region.shape != depth.shape:
            raise ValueError("Region must be an aligned boolean mask")
        keep &= region
    sample = np.zeros_like(keep)
    sample[::stride, ::stride] = True
    v, u = np.nonzero(keep & sample)
    z = depth[v, u].astype(np.float64)
    xyz = np.column_stack(((u-matrix[0, 2])*z/matrix[0, 0], (v-matrix[1, 2])*z/matrix[1, 1], z))
    return xyz, np.column_stack((v, u))
