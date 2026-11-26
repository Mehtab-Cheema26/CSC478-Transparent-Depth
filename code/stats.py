"""Cluster bootstrap over SCENES (frames within a scene are correlated, so resampling frames would understate
uncertainty). Each replicate draws scenes with replacement and takes the frame-weighted mean over the drawn scenes."""
import numpy as np, pandas as pd


def scene_bootstrap(values, scenes, n_boot=10000, seed=0, level=95):
    """values: per-frame numbers; scenes: matching scene ids. Returns (mean, low, high, n_scenes)."""
    d = pd.DataFrame(dict(v=np.asarray(values, float), s=np.asarray(scenes))).dropna()
    if d.empty:
        return (np.nan, np.nan, np.nan, 0)
    g = d.groupby("s").v.agg(["sum", "count"]); k = len(g)
    if k < 2:
        return (d.v.mean(), np.nan, np.nan, k)
    pick = np.random.default_rng(seed).integers(0, k, (n_boot, k))
    means = g["sum"].to_numpy()[pick].sum(1) / g["count"].to_numpy()[pick].sum(1)
    lo, hi = np.percentile(means, [(100 - level) / 2, 100 - (100 - level) / 2])
    return (d.v.mean(), lo, hi, k)


def paired_diff(df, a, b, metric="mae"):
    """Per-frame metric(a) - metric(b) on frames that have both. Negative = a is better."""
    p = df.pivot_table(index=["scene", "idx", "cam"], columns="method", values=metric)
    if a not in p or b not in p:
        return None
    d = (p[a] - p[b]).dropna()
    return d, d.index.get_level_values("scene")
