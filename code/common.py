"""Shared helpers: TransCG loading, frame manifest, metrics."""
import json, os, numpy as np, cv2
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIRS = [os.path.join(ROOT, d, "transcg") for d in ("transcg-data-5", "transcg-data-10", "transcg-data")]  # last: lab package
META = os.path.join(ROOT, "transcg-info", "transcg", "metadata.json")
CACHE = os.path.join(ROOT, "cache"); os.makedirs(CACHE, exist_ok=True)
CAMS = {1: "D435", 2: "L515"}

def scene_dir(scene):
    for d in DATA_DIRS:
        p = os.path.join(d, f"scene{scene}")
        if os.path.isdir(p): return p
    raise FileNotFoundError(scene)

def load_frame(scene, idx, cam):
    """cam 1=D435, 2=L515. Depth returned in metres, 0 = missing."""
    b = os.path.join(scene_dir(scene), str(idx))
    rd = lambda n, f=cv2.IMREAD_UNCHANGED: cv2.imread(os.path.join(b, n), f)
    rgb = cv2.cvtColor(rd(f"rgb{cam}.png"), cv2.COLOR_BGR2RGB)
    return dict(rgb=rgb,
                sen=rd(f"depth{cam}.png").astype(np.float32) / 1000.0,
                gt=rd(f"depth{cam}-gt.png").astype(np.float32) / 1000.0,
                mask=rd(f"depth{cam}-gt-mask.png") > 0)

def test_scenes_on_disk():
    meta = json.load(open(META))
    return [s for s in meta["test"] if any(os.path.isdir(os.path.join(d, f"scene{s}")) for d in DATA_DIRS)]

def metrics(pred, gt, region):
    """RMSE/MAE/REL/delta over region pixels with valid gt and finite pred. Returns dict (metres)."""
    v = region & (gt > 0) & np.isfinite(pred) & (pred > 0)
    if v.sum() == 0: return None
    p, g = pred[v], gt[v]
    r = np.maximum(p / g, g / p)
    return dict(rmse=float(np.sqrt(np.mean((p - g) ** 2))), mae=float(np.mean(np.abs(p - g))),
                rel=float(np.mean(np.abs(p - g) / g)), d105=float((r < 1.05).mean()),
                d110=float((r < 1.10).mean()), d125=float((r < 1.25).mean()), n=int(v.sum()))
