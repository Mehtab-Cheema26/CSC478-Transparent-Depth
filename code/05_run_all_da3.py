"""Run every method A-G with DA3 Mono. Resumable (appends to results/<out>.jsonl).
Usage: python 05_run_all_da3.py --device cuda [--mask-dir ../masks/NAME] [--skip-f] [--scale 1.0] [--limit N] [--out NAME]
Without --mask-dir the methods get the ground-truth (oracle) mask. With it they get the files in that folder.
SCORING ALWAYS USES THE GROUND-TRUTH GLASS PIXELS, whatever mask the methods were given.
F = AnchorD as published (uses no mask, so --skip-f lets you reuse it from the oracle run);
G = AnchorD with sensor depth set to NaN inside the method mask."""
import os, sys, json, time, argparse
os.environ["JAX_ENABLE_X64"] = "true"; os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import numpy as np, cv2, pandas as pd
from common import *
from align import *
from maskio import check_all_present, load_mask, mask_scores
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default=None)
ap.add_argument("--mask-dir", default=None); ap.add_argument("--skip-f", action="store_true"); a = ap.parse_args()
mask_name = os.path.basename(os.path.normpath(a.mask_dir)) if a.mask_dir else "oracle"
a.out = a.out or f"all_{mask_name}"
rows = json.load(open(os.path.join(ROOT, "manifest.json")))
if a.limit: rows = rows[:a.limit]
if a.mask_dir: check_all_present(a.mask_dir, rows)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
jl = os.path.join(ROOT, "results", f"{a.out}.jsonl")
# never resume into results produced with different settings
cfg = dict(mask=mask_name, scale=a.scale, skip_f=a.skip_f); cfg_path = os.path.join(ROOT, "results", f"{a.out}.config.json")
if os.path.exists(jl):
    old = json.load(open(cfg_path)) if os.path.exists(cfg_path) else None
    if old != cfg: raise SystemExit(f"{jl} exists with settings {old}, this run is {cfg}. Use a different --out.")
with open(cfg_path, "w") as f: json.dump(cfg, f)
from anchord import AnchorD
from anchord.models import get_da3
done = set()
if os.path.exists(jl):
    for l in open(jl): d = json.loads(l); done.add((d["scene"], d["idx"], d["cam"]))
da3 = get_da3(model="mono", device=a.device); solvers = {}; failed = []
rs = lambda x, interp: x if a.scale == 1 else cv2.resize(x, None, fx=a.scale, fy=a.scale, interpolation=interp)
for n, r in enumerate(rows):
    key = (r["scene"], r["idx"], r["cam"])
    if key in done: continue
    t0 = time.time(); fr = load_frame(*key)
    rgb = rs(fr["rgb"], cv2.INTER_AREA); sen = rs(fr["sen"], cv2.INTER_NEAREST); gt = rs(fr["gt"], cv2.INTER_NEAREST)
    full = load_mask(a.mask_dir, r, fr["mask"].shape) if a.mask_dir else fr["mask"]
    shrink = lambda m: rs(m.astype(np.uint8), cv2.INTER_NEAREST) > 0
    mask = shrink(full); gt_mask = shrink(fr["mask"]); H, W = sen.shape   # mask: given to methods; gt_mask: scoring only
    cf = os.path.join(CACHE, "DA3MONO-LARGE", f"{r['scene']}_{r['idx']}_{r['cam']}_s{a.scale}.npy"); os.makedirs(os.path.dirname(cf), exist_ok=True)
    if os.path.exists(cf): mde = np.load(cf)
    else:
        mde = da3.inference([rgb], process_res=W).depth[0]
        mde = cv2.resize(mde, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.float32); np.save(cf, mde)
    res, _ = run_methods(mde, sen, mask, "depth")
    pw = run_patchwise(mde, sen, mask, "depth", patch=max(16, int(96 * a.scale)))
    if res is None or pw is None:
        failed.append(key); print(f"WARNING {key}: too few trusted pixels to fit with this mask; frame has no results", flush=True); continue
    res.update(pw)
    if (W, H) not in solvers: solvers[(W, H)] = AnchorD(width=W, height=H, mde_device=a.device)
    sv = solvers[(W, H)]; s = np.where((sen > 0) & (sen < 20), sen, np.nan).astype(np.float32)
    if not a.skip_f: res["F"] = np.asarray(sv.predict(mde_depth=mde, sensor_depth=s))
    res["G"] = np.asarray(sv.predict(mde_depth=mde, sensor_depth=np.where(mask, np.nan, s).astype(np.float32)))
    T = gt_mask & (gt > 0); out = []; ms = mask_scores(mask, gt_mask)
    for m, p in res.items():
        mt = metrics(p, gt, T)
        if mt: out.append(dict(**r, method=m, mask_source=mask_name, mask_frac=float(gt_mask.mean()),
                              pred_mask_frac=float(mask.mean()), **ms, cov=float(np.isfinite(p[T]).mean()), **mt))
    with open(jl, "a") as f:
        for o in out: f.write(json.dumps(o) + "\n")
    print(f"[{n+1}/{len(rows)}] {key} {time.time()-t0:.0f}s", flush=True)
pd.read_json(jl, lines=True).to_csv(os.path.join(ROOT, "results", f"{a.out}.csv"), index=False); print("wrote csv")
if failed: print(f"{len(failed)} frame(s) produced no results: {failed}")
