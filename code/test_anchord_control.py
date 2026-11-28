"""CPU checks of the control logic with a stand-in solver (no AnchorD, data or GPU). Needs numpy and jax.
Usage: python test_anchord_control.py"""
import os, tempfile
import numpy as np
import jax
import anchord_control as ac


class FakeSolver:
    """Mimics AnchorD's random state: splits self.rng on every call and uses the subkey."""
    def __init__(self):
        self.rng = jax.random.PRNGKey(1337)

    def predict(self, *, mde_depth, sensor_depth):
        self.rng, sub = jax.random.split(self.rng)
        valid = sensor_depth[np.isfinite(sensor_depth)]
        idx = np.asarray(jax.random.choice(sub, valid.size, shape=(4,), replace=False))
        return mde_depth * valid[idx].mean()


def raises(fn, error=(Exception, SystemExit)):
    try:
        fn()
    except error:
        return True
    return False


rng = np.random.default_rng(0)
sen = rng.uniform(0.3, 1.5, (6, 8)).astype(np.float32); sen[0, 0] = 0; sen[0, 1] = 25
mde = rng.uniform(0.5, 1.0, (6, 8)).astype(np.float32)

# empty mask gives the same input as no mask; a real mask does not
empty = np.zeros(sen.shape, bool); some = empty.copy(); some[2:4] = True
assert ac.sensor_input(sen, None).tobytes() == ac.sensor_input(sen, empty).tobytes()
assert np.isnan(ac.sensor_input(sen, None)[0, :2]).all() and np.isnan(ac.sensor_input(sen, some)[2:4]).all()

# input fingerprints catch each kind of difference
plain_in = ac.describe_input("sensor", ac.sensor_input(sen, None)) | ac.describe_input("mde", mde)
assert ac.input_differences(plain_in, ac.describe_input("sensor", ac.sensor_input(sen, empty)) | ac.describe_input("mde", mde)) == []
masked_in = ac.describe_input("sensor", ac.sensor_input(sen, some)) | ac.describe_input("mde", mde)
assert ac.input_differences(plain_in, masked_in) == ["sensor_nan_sha256", "sensor_sha256"]
wide_in = ac.describe_input("sensor", ac.sensor_input(sen, None).astype(np.float64)) | ac.describe_input("mde", mde)
assert "sensor_dtype" in ac.input_differences(plain_in, wide_in)
flat_in = ac.describe_input("sensor", ac.sensor_input(sen, None).ravel()) | ac.describe_input("mde", mde)
assert ac.input_differences(plain_in, flat_in) == ["sensor_shape"]

# keys: stable, and different when any of seed, scene, viewpoint or camera changes
k = ac.key_words(ac.frame_key(0, 41, 216, 1))
assert k == ac.key_words(ac.frame_key(0, 41, 216, 1))
for other in [(1, 41, 216, 1), (0, 42, 216, 1), (0, 41, 217, 1), (0, 41, 216, 2)]:
    assert ac.key_words(ac.frame_key(*other)) != k

# uncontrolled calls depend on history; controlled calls do not
s = FakeSolver(); x = ac.sensor_input(sen, None)
assert any(not np.array_equal(s.predict(mde_depth=mde, sensor_depth=x), s.predict(mde_depth=mde, sensor_depth=x)) for _ in range(5))
key = ac.frame_key(0, 41, 216, 1)
first = ac.predict_with_key(s, key, mde, x)
for _ in range(3):
    s.predict(mde_depth=mde, sensor_depth=x)
assert np.array_equal(first, ac.predict_with_key(s, key, mde, x))
assert np.array_equal(first, ac.predict_with_key(FakeSolver(), key, mde, x))
assert np.array_equal(first, ac.predict_with_key(s, key, mde, ac.sensor_input(sen, empty)))


class IgnoresRng(FakeSolver):
    def predict(self, *, mde_depth, sensor_depth):
        return mde_depth


assert raises(lambda: ac.predict_with_key(IgnoresRng(), key, mde, x))
assert raises(lambda: ac.predict_with_key(object(), key, mde, x))

# conditions
assert ac.parse_condition("F") == ("F", None) and ac.parse_condition("G:oracle") == ("G", "oracle")
for bad in ["G", "G:", "F:oracle", "D:oracle", "G:../x", "G:.."]:
    assert raises(lambda: ac.parse_condition(bad)), bad

# depth comparison: NaN positions and tolerance
a = np.ones((3, 3)); b = a.copy(); b[0, 0] = np.nan
assert not ac.compare_depth(a, b)["same_finite"]
row = dict(mae=0.05, init_s=1.0, init_b=0.0, key=[1, 2])
assert ac.results_match(row, row, a, a + ac.PIXEL_TOL_M / 2)["passed"]
assert not ac.results_match(row, row, a, a + 2 * ac.PIXEL_TOL_M)["passed"]
assert not ac.results_match(row, dict(row, mae=0.05 + 2 * ac.MAE_TOL_M), a, a)["passed"]
assert not ac.results_match(row, dict(row, key=[1, 3]), a, a)["passed"]
assert not ac.results_match(row, dict(row, init_s=1.001), a, a)["passed"]

# order planning covers the same units
frames = [dict(scene=1, idx=0, cam=1), dict(scene=1, idx=0, cam=2)]
ids = lambda units: sorted((f["cam"], s, c) for f, s, c in units)
plain = ac.plan_units(frames, [0, 1], ["F", "G:oracle"])
turned = ac.plan_units(frames, [0, 1], ["F", "G:oracle"], reverse_frames=True, reverse_methods=True)
assert ids(plain) == ids(turned) and plain != turned and len(plain) == 8

# resume ledger and identity
with tempfile.TemporaryDirectory() as d:
    ledger = os.path.join(d, "rows.jsonl"); identity = os.path.join(d, "identity.json")
    r = dict(scene=1, idx=0, cam=1, seed=0, condition="F")
    ac.append_row(ledger, r); ac.append_row(ledger, dict(r, seed=1))
    with open(ledger, "a") as f:
        f.write('{"scene": 1, "id')
    assert [ac.unit_id(x) for x in ac.read_ledger(ledger)] == [(1, 0, 1, 0, "F"), (1, 0, 1, 1, "F")]
    ac.append_row(ledger, dict(r, seed=2))
    assert len(ac.read_ledger(ledger)) == 3
    ac.append_row(ledger, r)
    assert raises(lambda: ac.read_ledger(ledger), ValueError)
    assert raises(lambda: ac.check_identity(identity, {"a": 1}, True))
    ac.check_identity(identity, {"a": 1}, False)
    ac.check_identity(identity, {"a": 1}, True)
    assert raises(lambda: ac.check_identity(identity, {"a": 2}, True), SystemExit)

print("all AnchorD control logic checks passed")
