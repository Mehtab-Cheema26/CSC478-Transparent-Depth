"""Checks of the repeated-seed analysis on made-up rows with known answers (no data or GPU).
Usage: python test_anchord_analysis.py"""
import importlib, os, tempfile
import numpy as np, pandas as pd
import anchord_control as ac

an =importlib.import_module("21_analyze_anchord_pilot")
G = an.PRIMARY[0]
frames = [dict(scene=s, idx=i, cam=c) for s in (1, 2, 3) for i in (0, 1) for c in (1, 2)]
rows = []
for f in frames:
    for seed in (0, 1):
        base = 0.10 + 0.01 * f["scene"] + 0.002 * seed
        rows.append(dict(**f, seed=seed, condition="F", mae=base, cov=1.0, n=100))
        # G is exactly 1 cm better on L515 and 2 cm worse on D435, plus +/- 0.1 cm seed noise that averages out
        shift = (-0.01 if f["cam"] == 2 else 0.02) + (0.001 if seed else -0.001)
        rows.append(dict(**f, seed=seed, condition=G, mae=base + shift, cov=1.0, n=100))
df = pd.DataFrame(rows)
identity = dict(n_frames=len(frames), seeds=[0, 1], conditions=["F", G], scale=1.0)
direct = {"gdino_sam2_glass_dilate3": pd.DataFrame(
    [dict(**f, method="D", mae=0.10 + 0.01 * f["scene"], cov=1.0) for f in frames])}
text, paired = an.analyze(df, identity, direct)

pick = lambda camera, label: paired[(paired.camera == camera) & (paired.comparison == label)].diff_cm
assert np.isclose(pick("L515", f"{G} - F").mean(), -1.0) and np.isclose(pick("D435", f"{G} - F").mean(), 2.0)
assert np.isclose(pick("L515", "D[gdino_sam2_glass_dilate3] - F").mean(), -0.1)   # D minus the seed-averaged F
assert "-1.000 [-1.000, -1.000]" in text and "3/3 | 6/6" in text and "(primary)" in text
assert "## D435" in text and "## L515" in text

# seeds are not extra scenes or frames
table = df[df.condition == "F"].pivot(index=an.FRAME, columns="seed", values="mae")
s = an.summarize(table[table.index.get_level_values("cam") == 2])
assert s["scenes"] == 3 and s["frames"] == 6 and s["seeds"] == 2


def refuses(bad, **kw):
    try:
        an.analyze(bad, identity, kw.get("direct", {}))
    except SystemExit:
        return True
    return False


assert refuses(df.iloc[:-1])                                   # a missing row
assert refuses(pd.concat([df, df.iloc[:1]]))                    # a duplicate
assert refuses(pd.concat([df.iloc[:-1], df.iloc[:1]]))          # right count, wrong coverage
assert refuses(df, direct={"gdino_sam2_glass_dilate3": direct["gdino_sam2_glass_dilate3"].iloc[:-1]})

# NaN, Inf and impossible values stop the analysis, in the controlled rows and in imported D rows
name = "gdino_sam2_glass_dilate3"
for column, value in (("mae", np.nan), ("mae", np.inf), ("mae", -np.inf), ("mae", -1.0), ("cov", np.nan), ("cov", 1.5)):
    bad = df.copy()
    bad.loc[3, column] = value
    assert refuses(bad), (column, value)
    bad_d = direct[name].copy()
    bad_d.loc[3, column] = value
    assert refuses(df, direct={name: bad_d}), (column, value)
one_nan = pd.DataFrame({0: [1.0, np.nan]},
                       index=pd.MultiIndex.from_tuples([(1, 0, 1), (2, 0, 1)], names=an.FRAME))
try:
    an.summarize(one_nan)
    raise AssertionError("a NaN difference was accepted")
except SystemExit:
    pass

# every seed mean and the depth coverage are reported (seed 0 is -1.1 cm and seed 1 is -0.9 cm on L515)
assert "| Seed 0 | Seed 1 |" in text and "| -1.100 | -0.900 |" in text
assert "Depth coverage" in text and f"| D[{name}] | 100.000 | 100.000 | 100.000 |" in text
assert "differs between conditions or seeds: 0." in text

# a D file is used only with a matching verification record
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "d.csv")
    direct[name].to_csv(path, index=False)
    run = dict(identity, inputs_sha256="aa")
    entry = dict(verified=True, csv_sha256=ac.digest_file(path), problems=[])
    good = dict(inputs_sha256="aa", files={name: entry})
    used, omitted = an.load_verified_d([f"{name}={path}"], good, run)
    assert list(used) == [name] and not omitted
    for record, reason in ((None, "no verification record"),
                           (dict(good, inputs_sha256="bb"), "different run"),
                           (dict(good, files={name: dict(entry, verified=False, problems=["x"])}), "failed"),
                           (dict(good, files={name: dict(entry, csv_sha256="00")}), "differs")):
        used, omitted = an.load_verified_d([f"{name}={path}"], record, run)
        assert not used and reason in omitted[name], reason
    text_without, _ = an.analyze(df, identity, {}, omitted)
    assert "comparisons are left out" in text_without and f"D[{name}] - " not in text_without

# the row comparison behind the verification
check = importlib.import_module("22_verify_d_results")
expected = dict(mae=0.1, n=100, cov=1.0, pred_mask_frac=0.2, iou=0.5, precision=0.9, recall=0.6)
assert check.compare_row(pd.Series(expected), expected) == []
for field, value in (("mae", 0.1002), ("mae", np.nan), ("n", 101), ("pred_mask_frac", 0.2001), ("iou", 0.51)):
    assert check.compare_row(pd.Series(dict(expected, **{field: value})), expected) == [field], field
print("all AnchorD analysis checks passed")
