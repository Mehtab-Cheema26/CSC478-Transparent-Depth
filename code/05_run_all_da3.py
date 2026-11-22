"""Run every method A-G with DA3 Mono + ORACLE masks. Resumable (appends to results/all_oracle.jsonl).
Usage: python 05_run_all_da3.py --device cuda [--scale 1.0] [--limit N] [--out all_oracle]
F = AnchorD as published; G = AnchorD with sensor depth set to NaN inside the mask."""
import os, sys, json, time, argparse
os.environ["JAX_ENABLE_X64"] = "true"; os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import numpy as np, cv2, pandas as pd
from common import *
from align import *
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default="all_oracle"); a = ap.parse_args()
from anchord import AnchorD
from anchord.models import get_da3
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
jl = os.path.join(ROOT, "results", f"{a.out}.jsonl")
done = set()
if os.path.exists(jl):
    for l in open(jl): d = json.loads(l); done.add((d["scene"], d["idx"], d["cam"]))
rows = json.load(open(os.path.join(ROOT, "manifest.json")))
if a.limit: rows = rows[:a.limit]
da3 = get_da3(model="mono", device=a.device); solvers = {}
rs = lambda x, interp: x if a.scale == 1 else cv2.resize(x, None, fx=a.scale, fy=a.scale, interpolation=interp)
for n, r in enumerate(rows):
    key = (r["scene"], r["idx"], r["cam"])
    if key in done: continue
    t0 = time.time(); fr = load_frame(*key)
    rgb = rs(fr["rgb"], cv2.INTER_AREA); sen = rs(fr["sen"], cv2.INTER_NEAREST); gt = rs(fr["gt"], cv2.INTER_NEAREST)
    mask = rs(fr["mask"].astype(np.uint8), cv2.INTER_NEAREST) > 0; H, W = sen.shape
    cf = os.path.join(CACHE, "DA3MONO-LARGE", f"{r['scene']}_{r['idx']}_{r['cam']}_s{a.scale}.npy"); os.makedirs(os.path.dirname(cf), exist_ok=True)
    if os.path.exists(cf): mde = np.load(cf)
    else:
        mde = da3.inference([rgb], process_res=W).depth[0]
        mde = cv2.resize(mde, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32); np.save(cf, mde)
    res, _ = run_methods(mde, sen, mask, "depth")
    pw = run_patchwise(mde, sen, mask, "depth", patch=max(16, int(96 * a.scale)))
    if res is None or pw is None: continue
    res.update(pw)
    if (W, H) not in solvers: solvers[(W, H)] = AnchorD(width=W, height=H, mde_device=a.device)
    sv = solvers[(W, H)]; s = np.where((sen > 0) & (sen < 20), sen, np.nan).astype(np.float32)
    res["F"] = np.asarray(sv.predict(mde_depth=mde, sensor_depth=s))
    res["G"] = np.asarray(sv.predict(mde_depth=mde, sensor_depth=np.where(mask, np.nan, s).astype(np.float32)))
    T = mask & (gt > 0); out = []
    for m, p in res.items():
        mt = metrics(p, gt, T)
        if mt: out.append(dict(**r, method=m, mask_frac=float(mask.mean()), cov=float(np.isfinite(p[T]).mean()), **mt))
    with open(jl, "a") as f:
        for o in out: f.write(json.dumps(o) + "\n")
    print(f"[{n+1}/{len(rows)}] {key} {time.time()-t0:.0f}s", flush=True)
pd.read_json(jl, lines=True).to_csv(os.path.join(ROOT, "results", f"{a.out}.csv"), index=False); print("wrote csv")
