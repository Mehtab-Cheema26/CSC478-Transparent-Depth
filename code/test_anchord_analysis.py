"""Checks of the repeated-seed analysis on made-up rows with known answers (no data or GPU).
Usage: python test_anchord_analysis.py"""
import importlib
import numpy as np, pandas as pd

an = importlib.import_module("21_analyze_anchord_pilot")
G = an.PRIMARY[0]
frames = [dict(scene=s, idx=i, cam=c) for s in (1, 2, 3) for i in (0, 1) for c in (1, 2)]
rows = []
for f in frames:
    for seed in (0, 1):
        base = 0.10 + 0.01 * f["scene"] + 0.002 * seed
        rows.append(dict(**f, seed=seed, condition="F", mae=base))
        # G is exactly 1 cm better on L515 and 2 cm worse on D435, plus +/- 0.1 cm seed noise that averages out
        shift = (-0.01 if f["cam"] == 2 else 0.02) + (0.001 if seed else -0.001)
        rows.append(dict(**f, seed=seed, condition=G, mae=base + shift))
df = pd.DataFrame(rows)
identity = dict(n_frames=len(frames), seeds=[0, 1], conditions=["F", G], scale=1.0)
direct = {"gdino_sam2_glass_dilate3": pd.DataFrame(
    [dict(**f, method="D", mae=0.10 + 0.01 * f["scene"]) for f in frames])}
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
print("all AnchorD analysis checks passed")
