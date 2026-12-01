"""Establish where earlier method D results came from, before 21 compares them with a controlled AnchorD run.
The old CSVs do not record the DA3 cache or mask files, so D (deterministic, CPU only) is recalculated from files
whose hashes match the controlled run's inputs.json, and compared with the CSV frame by frame.
Usage: python 22_verify_d_results.py --run RUN_DIR --data-root DIR --cache-dir DIR
       --d-results MASKNAME=all_MASKNAME.csv ... [--mask-root DIR] [--out FILE]
Writes RUN_DIR/d_provenance.json (or --out). MASKNAME is 'oracle' or a mask folder the run used in G:MASKNAME.
A settings file next to a CSV (all_X.config.json) is checked and hashed when present."""
import argparse, json, os, platform
import cv2, numpy as np, pandas as pd
import common
from common import ROOT, load_frame, metrics
from align import run_methods
from maskio import load_mask, mask_scores
import anchord_control as ac

CODE = os.path.dirname(os.path.abspath(__file__))
FRAME = ["scene", "idx", "cam"]
MASK_COLUMNS = ["mask_source", "pred_mask_frac", "iou", "precision", "recall"]
EXACT_TOL = 1e-9    # mask scores and coverage are ratios of pixel counts; MAE uses the declared ac.MAE_TOL_M


def compare_row(row, expected):
    """Names of the fields in a CSV row that disagree with the recalculated values."""
    wrong = []
    for field, value in expected.items():
        got = float(row[field])
        tol = ac.MAE_TOL_M if field == "mae" else (0 if field == "n" else EXACT_TOL)
        if not (np.isfinite(got) and abs(got - value) <= tol):
            wrong.append(field)
    return wrong


def recalculate(frame, name, scale, mde, mask_root):
    """Method D and its mask scores, computed the way 05_run_all_da3.py computes them."""
    fr = load_frame(**frame)
    rs = lambda x, interp: x if scale == 1 else cv2.resize(x, None, fx=scale, fy=scale, interpolation=interp)
    shrink = lambda m: rs(m.astype(np.uint8), cv2.INTER_NEAREST) > 0
    sen, gt = rs(fr["sen"], cv2.INTER_NEAREST), rs(fr["gt"], cv2.INTER_NEAREST)
    gt_mask = shrink(fr["mask"])
    mask = gt_mask if name == "oracle" else shrink(load_mask(os.path.join(mask_root, name), frame, fr["mask"].shape))
    res, _ = run_methods(mde, sen, mask, "depth")
    if res is None:
        return None
    scored = gt_mask & (gt > 0)
    mt = metrics(res["D"], gt, scored)
    if mt is None:
        return None
    return dict(mae=mt["mae"], n=mt["n"], cov=float(np.isfinite(res["D"][scored]).mean()),
                pred_mask_frac=float(mask.mean()), **mask_scores(mask, gt_mask))


def input_files(frame, name, cache_dir, mask_root, scale):
    """{inputs.json field: path} for every file method D reads."""
    k = f"{frame['scene']}_{frame['idx']}_{frame['cam']}"
    base = os.path.join(common.scene_dir(frame["scene"]), str(frame["idx"]))
    files = {"da3_cache": os.path.join(cache_dir, "DA3MONO-LARGE", f"{k}_s{scale}.npy")}
    for n in (f"depth{frame['cam']}.png", f"depth{frame['cam']}-gt.png", f"depth{frame['cam']}-gt-mask.png"):
        files[n] = os.path.join(base, n)
    if name != "oracle":
        files[f"mask:{name}"] = os.path.join(mask_root, name, f"{k}.png")
    return files


def verify_file(name, path, identity, inputs, cache_dir, mask_root, hashes):
    entry = dict(csv_file=os.path.basename(path), csv_sha256=ac.digest_file(path), config_sha256=None,
                 n_frames=len(inputs), frames_checked=0, max_mae_diff_m=None, problems=[])
    problems = entry["problems"]
    config = os.path.splitext(path)[0] + ".config.json"
    if os.path.isfile(config):
        with open(config) as f:
            settings = json.load(f)
        entry["config_sha256"] = ac.digest_file(config)
        if settings.get("mask") != name or settings.get("scale") != identity["scale"]:
            problems.append(f"settings file says mask={settings.get('mask')} scale={settings.get('scale')}")
    table = pd.read_csv(path)
    # the first oracle run was saved before 05 wrote any mask column; every later file has all of them
    entry["no_mask_columns"] = name == "oracle" and not set(MASK_COLUMNS) & set(table.columns)
    required = FRAME + ["method", "mae", "n", "cov", "mask_frac"] + ([] if entry["no_mask_columns"] else MASK_COLUMNS)
    lacking = [c for c in required if c not in table.columns]
    if lacking:
        problems.append(f"columns missing from the file: {', '.join(lacking)}")
        entry["verified"] = False
        return entry
    d = table[table.method == "D"]
    keys = [f"{s}_{i}_{c}" for s, i, c in d[FRAME].itertuples(index=False)]
    if len(keys) != len(set(keys)) or set(keys) != set(inputs):
        problems.append(f"D rows do not cover the run's {len(inputs)} frames exactly once")
    if not entry["no_mask_columns"] and set(d.mask_source) != {name}:
        problems.append(f"mask_source in the file is {sorted(set(map(str, d.mask_source)))}, expected {name}")
    if problems:
        entry["verified"] = False
        return entry
    worst = 0.0
    for key, (_, row) in zip(keys, d.iterrows()):
        frame = {f: int(row[f]) for f in FRAME}
        files = input_files(frame, name, cache_dir, mask_root, identity["scale"])
        changed = []
        for field, file in files.items():
            if file not in hashes:
                hashes[file] = ac.digest_file(file) if os.path.isfile(file) else None
            if inputs[key].get(field) is None or hashes[file] != inputs[key][field]:
                changed.append(field)
        if changed:
            problems.append(f"{key}: not the file the run used, or not recorded by the run: {', '.join(changed)}")
            continue
        expected = recalculate(frame, name, identity["scale"], np.load(files["da3_cache"]), mask_root)
        if expected is None:
            problems.append(f"{key}: D could not be recalculated")
            continue
        if entry["no_mask_columns"]:
            # the file records only the reference glass area; for the oracle that is also the method's mask area
            expected = dict(mae=expected["mae"], n=expected["n"], cov=expected["cov"], mask_frac=expected["pred_mask_frac"])
        entry["fields_compared"] = sorted(expected)
        entry["frames_checked"] += 1
        wrong = compare_row(row, expected)
        if np.isfinite(row.mae):
            worst = max(worst, abs(float(row.mae) - expected["mae"]))
        if wrong:
            problems.append(f"{key}: CSV disagrees in {', '.join(wrong)}")
    entry["max_mae_diff_m"] = worst
    entry["verified"] = not problems and entry["frames_checked"] == len(inputs)
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data-root", nargs="+", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--mask-root", default=os.path.join(ROOT, "masks"))
    ap.add_argument("--d-results", nargs="+", required=True, metavar="MASKNAME=CSV")
    ap.add_argument("--out")
    a = ap.parse_args()
    common.DATA_DIRS[:] = [os.path.abspath(os.path.expanduser(d)) for d in a.data_root]
    with open(os.path.join(a.run, "identity.json")) as f:
        identity = json.load(f)
    with open(os.path.join(a.run, "inputs.json")) as f:
        inputs = json.load(f)
    if ac.digest_json(inputs) != identity["inputs_sha256"]:
        raise SystemExit("inputs.json does not match the run's identity.json")
    files, hashes = {}, {}
    for item in a.d_results:
        name, sep, path = item.partition("=")
        if not sep or os.path.basename(name) != name:
            raise SystemExit(f"--d-results expects MASKNAME=CSV, got {item!r}")
        entry = verify_file(name, os.path.expanduser(path), identity, inputs, os.path.expanduser(a.cache_dir),
                            os.path.expanduser(a.mask_root), hashes)
        files[name] = entry
        print(f"{name}: {'VERIFIED' if entry['verified'] else 'NOT VERIFIED'} "
              f"({entry['frames_checked']}/{entry['n_frames']} frames recalculated)", flush=True)
        for p in entry["problems"][:5]:
            print("   ", p)
    record = dict(inputs_sha256=identity["inputs_sha256"], frames_sha256=identity["frames_sha256"],
                  scale=identity["scale"], mae_tolerance_m=ac.MAE_TOL_M, files=files,
                  code_sha256={n: ac.digest_file(os.path.join(CODE, n)) for n in
                               ("22_verify_d_results.py", "align.py", "common.py", "maskio.py")},
                  versions=dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__))
    out = a.out or os.path.join(a.run, "d_provenance.json")
    with open(out, "w") as f:
        json.dump(record, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
