"""Random-state control for AnchorD runs.

AnchorD builds its initial guess from 64 random sensor pixels, drawn from `solver.rng`, which it advances on every
call. Without control, a result depends on how many calls came before it. Here the solver's rng is overwritten
before EVERY call with a key derived only from (repeat seed, scene, viewpoint, camera). The key deliberately does
not depend on the method or mask, so F and G for one frame and seed use the same key. Matching keys do not give
the same sampled pixels when the valid-pixel pools differ (a real mask change)."""
import hashlib, json, os
import numpy as np

# Declared before any controlled run. Two calls "match" only if all of these hold.
PIXEL_TOL_M = 1e-3     # largest per-pixel depth difference, metres (1 mm)
MAE_TOL_M = 1e-4       # difference in glass MAE, metres (0.01 cm)
INIT_TOL = 1e-6        # difference in the initial scale s and bias b


def frame_key(seed, scene, idx, cam):
    import jax
    k = jax.random.PRNGKey(int(seed))
    for v in (scene, idx, cam):
        k = jax.random.fold_in(k, int(v))
    return k


def key_words(key):
    return [int(x) for x in np.asarray(key).ravel()]


def predict_with_key(solver, key, mde, sensor):
    """One AnchorD call whose random state is fully set by `key`. Fails if the solver does not consume it."""
    if not hasattr(solver, "rng"):
        raise RuntimeError("solver has no `rng` attribute; this AnchorD version cannot be controlled this way")
    solver.rng = key
    depth = np.asarray(solver.predict(mde_depth=mde, sensor_depth=sensor))
    if np.array_equal(np.asarray(solver.rng), np.asarray(key)):
        raise RuntimeError("solver did not advance `rng`; its randomness may come from somewhere else")
    return depth


def parse_condition(spec):
    """'F' = no mask, 'G:oracle' = ground-truth mask, 'G:<name>' = masks/<name>/. Returns (method, mask_name)."""
    if spec == "F":
        return "F", None
    method, sep, name = spec.partition(":")
    if method != "G" or not sep or not name or os.path.basename(name) != name or name in (".", ".."):
        raise ValueError(f"condition must be F, G:oracle or G:<mask folder name>, got {spec!r}")
    return "G", name


def sensor_input(sen, mask):
    """Same preprocessing as 05_run_all_da3.py; mask=None gives F."""
    s = np.where((sen > 0) & (sen < 20), sen, np.nan).astype(np.float32)
    return s if mask is None else np.where(mask, np.nan, s).astype(np.float32)


INPUT_FIELDS = tuple(f"{n}_{f}" for n in ("sensor", "mde") for f in ("shape", "dtype", "nan_sha256", "sha256"))


def describe_input(name, array):
    """Fingerprint of an array exactly as it is passed to AnchorD."""
    a = np.ascontiguousarray(array)
    return {f"{name}_shape": list(a.shape), f"{name}_dtype": str(a.dtype),
            f"{name}_nan_sha256": hashlib.sha256(np.isnan(a).tobytes()).hexdigest(),
            f"{name}_sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def input_differences(row_a, row_b):
    """Names of the input properties (shape, dtype, NaN positions, bytes) that differ between two rows."""
    return [f for f in INPUT_FIELDS if row_a[f] != row_b[f]]


def compare_depth(a, b):
    """Pixelwise comparison of two predicted depth maps. Different NaN positions count as a mismatch."""
    if a.shape != b.shape:
        return dict(same_shape=False, same_finite=False, max_abs_m=float("inf"))
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    return dict(same_shape=True, same_finite=bool(np.array_equal(fa, fb)),
                max_abs_m=float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0)


def results_match(row_a, row_b, depth_a, depth_b):
    c = compare_depth(depth_a, depth_b)
    c["mae_diff_m"] = abs(row_a["mae"] - row_b["mae"])
    c["init_diff"] = max(abs(row_a["init_s"] - row_b["init_s"]), abs(row_a["init_b"] - row_b["init_b"]))
    c["passed"] = bool(c["same_finite"] and c["max_abs_m"] <= PIXEL_TOL_M and c["mae_diff_m"] <= MAE_TOL_M
                       and c["init_diff"] <= INIT_TOL and row_a["key"] == row_b["key"])
    return c


def unit_id(row):
    return (int(row["scene"]), int(row["idx"]), int(row["cam"]), int(row["seed"]), row["condition"])


def plan_units(frames, seeds, conditions, reverse_frames=False, reverse_methods=False):
    """Every (frame, seed, condition) to run. Order changes must never change any unit's result."""
    frames = list(reversed(frames)) if reverse_frames else list(frames)
    conditions = list(reversed(conditions)) if reverse_methods else list(conditions)
    return [(f, int(s), c) for s in seeds for f in frames for c in conditions]


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_ledger(path):
    """Finished rows. A partly written last line (run killed mid-write) is removed; damage elsewhere is an error."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        data = f.read()
    if data and not data.endswith(b"\n"):
        data = data[:data.rfind(b"\n") + 1]
        with open(path, "wb") as f:
            f.write(data)
    rows = [json.loads(line) for line in data.decode().splitlines()]
    ids = [unit_id(r) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate (frame, seed, condition) rows in {path}")
    return rows


def append_row(path, row):
    with open(path, "a", newline="\n") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def check_identity(path, identity, has_rows):
    """Write the run identity once; refuse to resume into results made with anything different."""
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != identity:
            changed = sorted(k for k in set(old) | set(identity) if old.get(k) != identity.get(k))
            raise SystemExit(f"cannot resume: these differ from the saved run: {changed}. Use a different --out.")
    elif has_rows:
        raise SystemExit(f"results exist but {path} is missing; cannot verify them. Use a different --out.")
    else:
        with open(path, "w") as f:
            json.dump(identity, f, indent=1)
