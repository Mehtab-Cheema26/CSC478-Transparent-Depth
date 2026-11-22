"""Week 1: run monocular depth model on manifest, cache raw output as float16 .npy.
Usage: python 02_run_mono.py [model_id]   default = Depth Anything V2 Small (HF). Output is relative INVERSE depth."""
import json, sys, os, torch, numpy as np, time
from PIL import Image
from transformers import pipeline
from tqdm import tqdm
from common import *
mid = sys.argv[1] if len(sys.argv) > 1 else "depth-anything/Depth-Anything-V2-Small-hf"
tag = mid.split("/")[-1]
out = os.path.join(CACHE, tag); os.makedirs(out, exist_ok=True)
pipe = pipeline("depth-estimation", model=mid, device="cpu")
for r in tqdm(json.load(open(os.path.join(ROOT, "manifest.json")))):
    f = os.path.join(out, f"{r['scene']}_{r['idx']}_{r['cam']}.npy")
    if os.path.exists(f): continue
    fr = load_frame(r["scene"], r["idx"], r["cam"])
    d = pipe(Image.fromarray(fr["rgb"]))["predicted_depth"].squeeze().numpy()
    np.save(f, d.astype(np.float32))  # native model resolution; resized at eval time
