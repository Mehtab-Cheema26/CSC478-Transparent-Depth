"""Control checks for 26_cleargrasp_anchord.py before any ClearGrasp repeated-seed run (new image sizes, new loader).
Four fixed frames (two D415, two D435), seeds 0 and 1, conditions F, G:empty and G:oracle. Every pass is a separate
process; full depth arrays are compared with the tolerances declared in anchord_control.py.
Usage: python 27_check_cleargrasp_controls.py --out NAME --data-root CLEARGRASP_ROOT [--cache-dir DIR] [--device cuda]
Writes results/cleargrasp_anchord/NAME/report.md and report.json. Exit code 1 if any check fails."""
import argparse, json, os, subprocess, sys
import numpy as np
from common import ROOT
import anchord_control as ac

CODE = os.path.dirname(os.path.abspath(__file__))
KEYS = ["cg_real-test_d415_000000000", "cg_real-test_d415_000000045", "cg_real-test_d435_000000000",
        "cg_real-val_d435_000000086"]      # fixed before any ClearGrasp AnchorD result was seen
CONDITIONS = ["F", "G:empty", "G:oracle"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", required=True); ap.add_argument("--data-root", required=True)
ap.add_argument("--cache-dir"); ap.add_argument("--device", default="cuda"); ap.add_argument("--scale", type=float, default=1.0)
a = ap.parse_args()
base = os.path.join(ROOT, "results", "cleargrasp_anchord", a.out)
if os.path.exists(base):
    raise SystemExit(f"{base} already exists. Use a new --out.")


def run(name, seeds="0,1", extra=()):
    cmd = [sys.executable, os.path.join(CODE, "26_cleargrasp_anchord.py"), "--out", f"{a.out}/{name}", "--seeds", seeds,
           "--keys", ",".join(KEYS), "--conditions", *CONDITIONS, "--data-root", a.data_root, "--device", a.device,
           "--scale", str(a.scale), "--save-depth", *extra] + (["--cache-dir", a.cache_dir] if a.cache_dir else [])
    print(f"=== pass: {name} {' '.join(extra)}", flush=True)
    subprocess.run(cmd, check=True)
    return os.path.join(base, name)


load = lambda folder: {ac.unit_id(r): r for r in ac.read_ledger(os.path.join(folder, "rows.jsonl"))}


def depth(folder, unit):
    s, i, c, seed, cond = unit
    with np.load(os.path.join(folder, "depth", f"{s}_{i}_{c}_seed{seed}_{cond.replace(':', '-')}.npz")) as z:
        return z["depth"]


results = []


def record(check, passed, comps, detail):
    worst = lambda k: max((c[k] for c in comps if k in c), default=0.0)
    results.append(dict(check=check, passed=bool(passed), n=len(comps), worst_pixel_m=worst("max_abs_m"),
                        worst_mae_diff_m=worst("mae_diff_m"), detail=detail))
    print(f"{'PASS' if passed else 'FAIL'}: {check} ({detail})", flush=True)


def against(check, ref_dir, other_dir):
    ref, other = load(ref_dir), load(other_dir)
    if set(ref) != set(other):
        return record(check, False, [], f"different units: {len(ref)} vs {len(other)}")
    comps = [ac.results_match(ref[u], other[u], depth(ref_dir, u), depth(other_dir, u)) for u in sorted(ref)]
    ok = sum(c["passed"] for c in comps)
    record(check, ok == len(comps), comps, f"{ok}/{len(comps)} units match")


ref = run("1_reference")
rows = load(ref)
keys_ok = all(r["key"] == ac.key_words(ac.frame_key(r["seed"], r["scene"], r["idx"], r["cam"])) for r in rows.values())
shared = all(len({tuple(r["key"]) for u, r in rows.items() if u[:4] == f}) == 1 for f in {u[:4] for u in rows})
record("keys follow the declared rule and are shared by all conditions", keys_ok and shared, [], f"{len(rows)} units")
f_rows = {u: r for u, r in rows.items() if u[4] == "F"}
changed = sum(abs(f_rows[(s, i, c, 0, "F")]["init_s"] - f_rows[(s, i, c, 1, "F")]["init_s"]) > ac.INIT_TOL
              for (s, i, c, seed, _) in f_rows if seed == 0)
record("changing the seed changes the initial estimate", changed == len(KEYS), [], f"{changed}/{len(KEYS)} frames")
pairs = [(u, (*u[:4], "G:empty")) for u in f_rows]
same_in = sum(not ac.input_differences(rows[f], rows[g]) and rows[g]["mask_pixels"] == 0 for f, g in pairs)
record("G:empty inputs equal F (shape, dtype, NaN positions, bytes)", same_in == len(pairs), [], f"{same_in}/{len(pairs)}")
comps = [ac.results_match(rows[f], rows[g], depth(ref, f), depth(ref, g)) for f, g in pairs]
record("G:empty depth matches F", all(c["passed"] for c in comps), comps, f"{sum(c['passed'] for c in comps)}/{len(comps)}")
oracle = sum(bool(ac.input_differences(rows[f], rows[(*f[:4], "G:oracle")])) for f in f_rows)
record("the reference mask really changes AnchorD's sensor input", oracle == len(f_rows), [], f"{oracle}/{len(f_rows)}")
against("repeat in a fresh process, frames and methods reversed", ref, run("2_reversed", extra=("--reverse-frames", "--reverse-methods")))
against("seed order reversed", ref, run("3_reversed_seeds", seeds="1,0"))
resume = run("4_resume", extra=("--stop-after", "5"))
with open(os.path.join(resume, "rows.jsonl"), "a") as f:
    f.write('{"truncated": ')                              # a line cut off mid-write must be dropped on resume
run("4_resume")
against("resume after interruption matches the uninterrupted run", ref, resume)

passed = all(r["passed"] for r in results)
times = sorted(r["seconds"] for r in rows.values())
lines = [f"# ClearGrasp AnchorD control checks: {'PASSED' if passed else 'FAILED'}", "",
         f"Frames {', '.join(KEYS)}; seeds 0 and 1; conditions {', '.join(CONDITIONS)}; scale {a.scale}; device {a.device}.",
         f"Tolerances: pixel {ac.PIXEL_TOL_M * 1000:g} mm, glass MAE {ac.MAE_TOL_M * 100:g} cm, initial s/b {ac.INIT_TOL:g}.",
         "", "| Check | Result | Worst pixel diff (mm) | Worst MAE diff (cm) | Detail |", "|---|---|---:|---:|---|"]
lines += [f"| {r['check']} | {'PASS' if r['passed'] else 'FAIL'} | {r['worst_pixel_m'] * 1000:.6f} | "
          f"{r['worst_mae_diff_m'] * 100:.6f} | {r['detail']} |" for r in results]
lines += ["", f"Median {np.median(times):.1f} s per AnchorD call in the reference pass (first call included)."]
with open(os.path.join(base, "report.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(base, "report.json"), "w") as f:
    json.dump(dict(passed=passed, keys=KEYS, conditions=CONDITIONS, results=results), f, indent=1)
print("\n".join(lines))
sys.exit(0 if passed else 1)
