"""Control checks that must pass before any repeated-seed pilot: the four pilot smoke frames first, then, only if
those all pass, every pilot frame with an empty predicted mask.
Usage: python 20_check_anchord_controls.py --out NAME [--device cuda] [--data-root DIR] [--cache-dir DIR] [--scale 1.0]
Every pass is a separate process. Full depth arrays are compared, not only rounded errors.
Writes results/anchord_controlled/NAME/report.md and report.json. Exit code 1 if any check fails."""
import argparse, json, os, subprocess, sys
import numpy as np
from common import ROOT
import anchord_control as ac

CODE = os.path.dirname(os.path.abspath(__file__))
SMOKE = os.path.join(ROOT, "controls", "pilot_masks", "smoke_frames.json")
EMPTY_G = ["G:gdino_sam2_glass_dilate3", "G:gdino_sam2_glass"]   # both are empty on the 'empty' smoke frames
EMPTY_FRAMES = os.path.join(ROOT, "controls", "pilot_masks", "empty_frames.json")
CONDITIONS = ["F"] + EMPTY_G + ["G:oracle"]
PILOT_FRAMES = 152

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
ap.add_argument("--data-root", nargs="+"); ap.add_argument("--cache-dir"); ap.add_argument("--scale", type=float, default=1.0)
a = ap.parse_args()
base = os.path.join(ROOT, "results", "anchord_controlled", a.out)
if os.path.exists(base):
    raise SystemExit(f"{base} already exists. Use a new --out so every check starts from nothing.")
with open(SMOKE) as f:
    smoke = json.load(f)


def run(name, seeds="0", extra=(), frames=SMOKE, conditions=CONDITIONS):
    cmd = [sys.executable, os.path.join(CODE, "19_anchord_controlled.py"), "--out", f"{a.out}/{name}", "--seeds", seeds,
           "--frames", frames, "--conditions", *conditions, "--device", a.device, "--scale", str(a.scale), "--save-depth", *extra]
    if a.data_root:
        cmd += ["--data-root", *a.data_root]
    if a.cache_dir:
        cmd += ["--cache-dir", a.cache_dir]
    print(f"=== pass: {name} {' '.join(extra)}", flush=True)
    subprocess.run(cmd, check=True)
    return os.path.join(base, name)


def load(folder):
    return {ac.unit_id(r): r for r in ac.read_ledger(os.path.join(folder, "rows.jsonl"))}


def depth(folder, unit):
    scene, idx, cam, seed, condition = unit
    with np.load(os.path.join(folder, "depth", f"{scene}_{idx}_{cam}_seed{seed}_{condition.replace(':', '-')}.npz")) as z:
        return z["depth"]


results = []


def record(check, passed, comparisons, detail):
    worst = lambda k: max((c[k] for c in comparisons if k in c), default=0.0)
    results.append(dict(check=check, passed=bool(passed), n=len(comparisons), worst_pixel_m=worst("max_abs_m"),
                        worst_mae_diff_m=worst("mae_diff_m"), detail=detail))
    print(f"{'PASS' if passed else 'FAIL'}: {check} ({detail})", flush=True)


def against_reference(check, ref_dir, other_dir, seeds=(0,)):
    ref, other = load(ref_dir), load(other_dir)
    wanted = sorted(u for u in ref if u[3] in seeds)
    if sorted(other) != wanted:
        record(check, False, [], f"unit coverage differs: {len(other)} vs {len(wanted)}")
        return
    comps = [ac.results_match(ref[u], other[u], depth(ref_dir, u), depth(other_dir, u)) for u in wanted]
    record(check, all(c["passed"] for c in comps), comps, f"{sum(c['passed'] for c in comps)}/{len(comps)} units match")


p1 = run("1_reference", seeds="0,1")
ref = load(p1)

# per-frame / per-seed control
by_frame_seed = {}
for u, r in ref.items():
    by_frame_seed.setdefault(u[:4], []).append(tuple(r["key"]))
same_across_conditions = all(len(set(keys)) == 1 for keys in by_frame_seed.values())
unique = len({keys[0] for keys in by_frame_seed.values()}) == len(by_frame_seed)
as_declared = all(tuple(r["key"]) == tuple(ac.key_words(ac.frame_key(r["seed"], r["scene"], r["idx"], r["cam"]))) for r in ref.values())
seed_changes_start = [abs(ref[u]["init_s"] - ref[u[:3] + (1,) + u[4:]]["init_s"]) > ac.INIT_TOL for u in ref if u[3] == 0]
record("keys: one per (frame, seed), shared by all conditions, matching the declared rule",
       same_across_conditions and unique and as_declared, [], f"{len(by_frame_seed)} frame/seed keys")
record("seed control: changing the seed changes the starting estimate", all(seed_changes_start), [],
       f"{sum(seed_changes_start)}/{len(seed_changes_start)} units have a different initial scale")

# empty-mask equivalence and real mask changes
empty = [(r["scene"], r["idx"], r["cam"]) for r in smoke if r["case"] == "empty"]
nonempty = [(r["scene"], r["idx"], r["cam"]) for r in smoke if r["case"] == "nonempty"]


def empty_mask_checks(label, folder, frames):
    rows, comps, same_inputs = load(folder), [], 0
    for frame in frames:
        for seed in (0, 1):
            f = frame + (seed, "F")
            for cond in EMPTY_G:
                g = frame + (seed, cond)
                same_inputs += rows[g]["mask_pixels"] == 0 and not ac.input_differences(rows[f], rows[g])
                comps.append(ac.results_match(rows[f], rows[g], depth(folder, f), depth(folder, g)))
    record(f"{label}: F and G inputs equal (shape, dtype, NaN positions, bytes)", same_inputs == len(comps), [],
           f"{same_inputs}/{len(comps)} pairs, all with zero mask pixels")
    record(f"{label}: F and G give matching depth", all(c["passed"] for c in comps), comps,
           f"{sum(c['passed'] for c in comps)}/{len(comps)} pairs match")


empty_mask_checks("empty smoke cases", p1, empty)
changed = [ref[fr + (s, "F")]["sensor_sha256"] != ref[fr + (s, "G:oracle")]["sensor_sha256"] for fr in nonempty for s in (0, 1)]
changed += [ref[fr + (0, "F")]["sensor_sha256"] != ref[fr + (0, EMPTY_G[0])]["sensor_sha256"] for fr in nonempty]
record("nonempty cases really change AnchorD's sensor input", all(changed), [], f"{sum(changed)}/{len(changed)}")

# repeatability, order independence, resume
against_reference("repeat in a fresh process", p1, run("2_repeat"))
against_reference("method order reversed", p1, run("3_reversed_methods", extra=["--reverse-methods"]))
against_reference("frame order reversed", p1, run("4_reversed_frames", extra=["--reverse-frames"]))
against_reference("seed order reversed (different earlier calls)", p1, run("5_reversed_seeds", seeds="1,0"), seeds=(0, 1))
stop_after = 5
partial = run("6_resume", extra=["--stop-after", str(stop_after)])
n_partial = len(load(partial))
with open(os.path.join(partial, "rows.jsonl"), "a") as f:
    f.write('{"scene": 41, "idx"')   # a line cut off mid-write
run("6_resume")
with open(os.path.join(partial, "runlog.jsonl")) as f:
    log = [json.loads(line) for line in f]
total = len(smoke) * len(CONDITIONS)
record("resume: stopped run continues without redoing or losing units",
       n_partial == stop_after and len(log) == 2 and log[1]["already_done"] == stop_after
       and log[1]["to_do"] == total - stop_after and len(load(partial)) == total, [],
       f"stopped at {n_partial}, then ran {log[-1]['to_do']} more")
against_reference("resume: results match the uninterrupted run", p1, partial)

# diagnostic only (no pass/fail): the old behaviour, to show the checks can detect the problem
legacy_dir = run("7_uncontrolled_diagnostic", extra=["--uncontrolled"])
legacy = []
for frame in empty:
    f = frame + (0, "F")
    legacy += [ac.compare_depth(depth(legacy_dir, f), depth(legacy_dir, frame + (0, c)))["max_abs_m"] for c in EMPTY_G]

# expansion to all pilot frames with empty predictions, only once everything above has passed
if all(r["passed"] for r in results):
    with open(EMPTY_FRAMES) as f:
        all_empty = [(r["scene"], r["idx"], r["cam"]) for r in json.load(f)]
    p8 = run("8_all_empty", seeds="0,1", frames=EMPTY_FRAMES, conditions=["F", *EMPTY_G])
    empty_mask_checks(f"all {len(all_empty)} empty cases", p8, all_empty)
    full, shared = load(p8), [u for u in ref if u[:3] in empty and u[4] in ["F", *EMPTY_G]]
    comps = [ac.results_match(ref[u], full[u], depth(p1, u), depth(p8, u)) for u in shared]
    record("a different frame list gives the same results for shared units", all(c["passed"] for c in comps), comps,
           f"{sum(c['passed'] for c in comps)}/{len(comps)} units match")
else:
    record("all empty cases", False, [], "not run: a smoke check failed; investigate that first")

# timing, skipping each process's first call (JIT compilation)
times = []
for name in sorted(os.listdir(base)):
    path = os.path.join(base, name, "rows.jsonl")
    if os.path.exists(path):
        with open(path) as f:
            times += [json.loads(line)["seconds"] for line in f.read().splitlines()[1:]]
per_call = float(np.median(times))
with open(os.path.join(p1, "identity.json")) as f:
    identity = json.load(f)
passed = all(r["passed"] for r in results)
report = dict(passed=passed, tolerances=dict(pixel_m=ac.PIXEL_TOL_M, mae_m=ac.MAE_TOL_M, init=ac.INIT_TOL), checks=results,
              uncontrolled_empty_F_vs_G_max_pixel_m=legacy, median_seconds_per_call=per_call,
              scale=a.scale, device=identity["device"], versions=identity["versions"], anchord=identity["anchord"],
              seed_effect_mae_cm=[dict(frame="_".join(map(str, u[:3])), condition=u[4],
                                       seed0=ref[u]["mae"] * 100, seed1=ref[u[:3] + (1,) + u[4:]]["mae"] * 100)
                                  for u in sorted(ref) if u[3] == 0])
with open(os.path.join(base, "report.json"), "w") as f:
    json.dump(report, f, indent=1)
lines = [f"# AnchorD control checks: {'PASSED' if passed else 'FAILED'}", "",
         f"Device: {identity['device']['kind']} ({identity['device']['platform']}), scale {a.scale}. "
         f"AnchorD commit: {identity['anchord']['commit']}.",
         f"Tolerances (declared in code before running): pixel {ac.PIXEL_TOL_M * 1000:g} mm, glass MAE {ac.MAE_TOL_M * 100:g} cm, "
         f"initial s/b {ac.INIT_TOL:g}.", "", "| Check | Result | Worst pixel diff (mm) | Worst MAE diff (cm) | Detail |",
         "|---|---|---:|---:|---|"]
for r in results:
    num = lambda v, k: f"{v * k:.6f}" if r["n"] else "-"
    lines.append(f"| {r['check']} | {'PASS' if r['passed'] else 'FAIL'} | {num(r['worst_pixel_m'], 1000)} | "
                 f"{num(r['worst_mae_diff_m'], 100)} | {r['detail']} |")
lines += ["", "Diagnostic (not pass/fail): with random state left uncontrolled, empty-mask F vs G largest pixel difference was "
          f"{max(legacy) * 1000:.3f} mm.", "", "## Seed effect on glass MAE (cm)", "", "| Frame | Condition | Seed 0 | Seed 1 |",
          "|---|---|---:|---:|"]
lines += [f"| {s['frame']} | {s['condition']} | {s['seed0']:.3f} | {s['seed1']:.3f} |" for s in report["seed_effect_mae_cm"]]
lines += ["", f"Median {per_call:.1f} s per AnchorD call (first call of each process excluded). "
          f"AnchorD time for {PILOT_FRAMES} frames: about {per_call * PILOT_FRAMES / 3600:.2f} h per condition per seed."]
with open(os.path.join(base, "report.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if passed else 1)
