"""Methods A, B, C, C2, D, E0 and E on ClearGrasp, computed exactly as 05_run_all_da3.py computes them on TransCG.
Usage: python 28_cleargrasp_simple.py --data-root CLEARGRASP_ROOT --mask oracle|<mask folder> [--cache-dir ../cache]
       [--mask-root ../masks]
Writes results/cleargrasp_simple/<mask>.csv (one row per frame and method) and <mask>.identity.json (input and code
hashes). Deterministic, CPU only. Scoring uses the dataset's glass mask with valid reference depth, whatever mask the
methods were given."""
import argparse, json, os
import cleargrasp_data as cg
import cv2, numpy as np, pandas as pd
from common import ROOT, metrics
from align import run_methods, run_patchwise
from maskio import mask_scores
import anchord_control as ac

CODE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--cache-dir", default=os.path.join(ROOT, "cache"))
    ap.add_argument("--mask-root", default=os.path.join(ROOT, "masks"))
    a = ap.parse_args()
    if a.mask != "oracle" and os.path.basename(a.mask) != a.mask:
        raise SystemExit("--mask is 'oracle' or a folder name under --mask-root")
    out_dir = os.path.join(ROOT, "results", "cleargrasp_simple")
    out = os.path.join(out_dir, f"{a.mask}.csv")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; results are not overwritten")
    frames = json.load(open(os.path.join(ROOT, "cleargrasp_manifest.json")))["frames"]
    rows, inputs = [], {}
    for n, r in enumerate(frames, 1):
        k = cg.frame_key(r)
        cache = os.path.join(a.cache_dir, "DA3MONO-LARGE", f"{k}_s1.0.npy")
        mask_file = None if a.mask == "oracle" else os.path.join(a.mask_root, a.mask, k + ".png")
        inputs[k] = dict(da3_cache=ac.digest_file(cache), **{kind: ac.digest_file(cg.file_path(a.data_root, r, kind))
                                                             for kind in cg.FILES})
        if any(inputs[k][kind] != r["sha256"][kind] for kind in cg.FILES):
            raise SystemExit(f"{k}: input files differ from cleargrasp_manifest.json")
        fr = cg.load_frame(a.data_root, r)
        gt_mask = fr["mask"]
        if mask_file is None:
            mask = gt_mask
        else:
            m = cv2.imread(mask_file, cv2.IMREAD_UNCHANGED)
            if m is None or m.ndim != 2 or m.shape != gt_mask.shape:
                raise SystemExit(f"missing or wrongly sized mask: {mask_file}")
            mask = m > 0
            inputs[k]["mask"] = ac.digest_file(mask_file)
        mde = np.load(cache)
        res, _ = run_methods(mde, fr["sen"], mask, "depth")
        pw = run_patchwise(mde, fr["sen"], mask, "depth", patch=96)
        if res is None or pw is None:
            raise SystemExit(f"{k}: too few trusted pixels to fit; no frame is skipped silently")
        res.update(pw)
        T = gt_mask & (fr["gt"] > 0)
        ms = mask_scores(mask, gt_mask)
        for method, pred in res.items():
            mt = metrics(pred, fr["gt"], T)
            if mt is None:
                raise SystemExit(f"{k} {method}: no scorable glass pixels")
            rows.append(dict(frame_key=k, split=r["split"], camera=r["camera"], id=r["id"], method=method,
                             mask_source=a.mask, mask_frac=float(gt_mask.mean()), pred_mask_frac=float(mask.mean()),
                             **ms, cov=float(np.isfinite(pred[T]).mean()), **mt))
        if n % 25 == 0 or n == len(frames):
            print(f"[{n}/{len(frames)}] {k}", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    identity = dict(mask=a.mask, n_frames=len(frames), inputs_sha256=ac.digest_json(inputs), csv_sha256=ac.digest_file(out),
                    manifest_sha256=ac.digest_file(os.path.join(ROOT, "cleargrasp_manifest.json")),
                    code_sha256={f: ac.digest_file(os.path.join(CODE, f)) for f in
                                 ("28_cleargrasp_simple.py", "align.py", "common.py", "cleargrasp_data.py", "maskio.py")})
    with open(os.path.join(out_dir, f"{a.mask}.identity.json"), "w") as f:
        json.dump(identity, f, indent=1)
    print(f"wrote {out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
