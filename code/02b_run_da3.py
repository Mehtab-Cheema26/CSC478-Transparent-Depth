"""Cache Depth Anything 3 Mono output (same call AnchorD makes). Resumable. Usage: python 02b_run_da3.py [cpu|cuda]"""
import json, sys, os, numpy as np, cv2
from tqdm import tqdm
from common import *
from depth_anything_3.api import DepthAnything3
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
out = os.path.join(CACHE, "DA3MONO-LARGE"); os.makedirs(out, exist_ok=True)
model = DepthAnything3.from_pretrained("depth-anything/DA3MONO-LARGE").to(device=dev)
for r in tqdm(json.load(open(os.path.join(ROOT, "manifest.json")))):
    f = os.path.join(out, f"{r['scene']}_{r['idx']}_{r['cam']}.npy")
    if os.path.exists(f): continue
    fr = load_frame(r["scene"], r["idx"], r["cam"])
    d = model.inference([fr["rgb"]], process_res=fr["rgb"].shape[1]).depth[0]
    d = cv2.resize(d, (fr["rgb"].shape[1], fr["rgb"].shape[0]), interpolation=cv2.INTER_NEAREST)
    np.save(f, d.astype(np.float32))
