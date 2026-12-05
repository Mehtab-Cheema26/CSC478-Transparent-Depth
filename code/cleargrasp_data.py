"""ClearGrasp real test and validation images (cleargrasp-dataset-test-val.tar), loaded in the TransCG conventions.

Layout: <root>/<split>/<camera>/<id>-transparent-rgb-img.jpg, -transparent-depth-img.exr (raw sensor),
-opaque-depth-img.exr (reference depth from spray-painted copies), -mask.png (transparent objects), plus one
camera_intrinsics.yaml per folder. Depth is in metres; every EXR channel holds the same values.
Returned like common.load_frame: rgb uint8 RGB, depths float32 metres with 0 = missing, mask bool.
Usage: python cleargrasp_data.py ROOT [--out ../cleargrasp_manifest.json]   writes the frame list with file hashes."""
import argparse, json, os, re
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")   # must be set before cv2 is imported
import cv2, numpy as np

FOLDERS = (("real-test", "d415"), ("real-test", "d435"), ("real-val", "d435"))
FILES = {"rgb": "transparent-rgb-img.jpg", "sensor": "transparent-depth-img.exr",
         "reference": "opaque-depth-img.exr", "mask": "mask.png"}


def frame_key(r):
    """File-name-safe id, e.g. cg_real-test_d415_000000007. Used for caches, masks and results."""
    return f"cg_{r['split']}_{r['camera']}_{r['id']}"


def frame_dir(root, r):
    return os.path.join(root, r["split"], r["camera"])


def file_path(root, r, kind):
    return os.path.join(frame_dir(root, r), f"{r['id']}-{FILES[kind]}")


def read_intrinsics(path):
    """fx, fy, cx, cy, width, height from the dataset's small YAML file."""
    text = open(path).read()
    get = lambda k: float(re.search(rf"^{k}:\s*([0-9.]+)", text, re.M).group(1))
    return dict(fx=get("fx"), fy=get("fy"), cx=get("cx"), cy=get("cy"), width=int(get("xres")), height=int(get("yres")))


def _depth(path):
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError(f"unreadable depth (is OpenCV built with OpenEXR?): {path}")
    a = (a if a.ndim == 2 else a[..., 0]).astype(np.float32)
    return np.where(np.isfinite(a) & (a > 0), a, 0).astype(np.float32)


def load_frame(root, r):
    rgb = cv2.imread(file_path(root, r, "rgb"), cv2.IMREAD_COLOR)
    mask = cv2.imread(file_path(root, r, "mask"), cv2.IMREAD_UNCHANGED)
    if rgb is None or mask is None:
        raise ValueError(f"unreadable image or mask for {frame_key(r)}")
    out = dict(rgb=cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), sen=_depth(file_path(root, r, "sensor")),
               gt=_depth(file_path(root, r, "reference")), mask=(mask if mask.ndim == 2 else mask[..., 0]) > 0,
               K=read_intrinsics(os.path.join(frame_dir(root, r), "camera_intrinsics.yaml")))
    shapes = {k: out[k].shape[:2] for k in ("rgb", "sen", "gt", "mask")}
    if len(set(shapes.values())) != 1 or shapes["rgb"] != (out["K"]["height"], out["K"]["width"]):
        raise ValueError(f"{frame_key(r)}: sizes disagree {shapes}, intrinsics {out['K']}")
    return out


def list_frames(root):
    """Every frame that has all four files. Stray files such as '... (copy).jpg' are ignored."""
    frames = []
    for split, camera in FOLDERS:
        d = os.path.join(root, split, camera)
        ids = sorted({m.group(1) for f in os.listdir(d) if (m := re.fullmatch(r"(\d{9})-mask\.png", f))})
        for i in ids:
            r = dict(split=split, camera=camera, id=i)
            missing = [k for k in FILES if not os.path.isfile(file_path(root, r, k))]
            if missing:
                raise SystemExit(f"{frame_key(r)} lacks {missing}")
            frames.append(r)
    return frames


def main():
    import hashlib
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="the extracted cleargrasp-dataset-test-val folder")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cleargrasp_manifest.json"))
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; the frame list is frozen once written")
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    frames = list_frames(a.root)
    for r in frames:
        load_frame(a.root, r)                       # fails on any unreadable or mismatched frame
        r["sha256"] = {k: sha(file_path(a.root, r, k)) for k in FILES}
    intrinsics = {f"{s}/{c}": sha(os.path.join(a.root, s, c, "camera_intrinsics.yaml")) for s, c in FOLDERS}
    with open(a.out, "w") as f:
        json.dump(dict(source="cleargrasp-dataset-test-val.tar, real-test and real-val", n_frames=len(frames),
                       intrinsics_sha256=intrinsics, frames=frames), f, indent=1)
    counts = {f"{s}/{c}": sum(r["split"] == s and r["camera"] == c for r in frames) for s, c in FOLDERS}
    print(f"wrote {a.out}: {len(frames)} frames {counts}")


if __name__ == "__main__":
    main()
