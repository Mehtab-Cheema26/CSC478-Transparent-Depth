"""Standalone relative-geometry diagnostics; reference-fitted values are not deployable predictions."""
import numpy as np


def check_fingerprints(current, original, cache_kind):
    """A fresh diagnostic may change the prior, never its sensor/reference inputs."""
    if cache_kind not in ("original", "fresh"):
        raise ValueError("Unknown cache kind")
    if len(current) != 4 or "da3_cache" not in current:
        raise ValueError("Incomplete input fingerprints")
    for name, checksum in current.items():
        if name not in original:
            raise ValueError(f"Unknown input: {name}")
        if checksum != original[name] and not (cache_kind == "fresh" and name == "da3_cache"):
            raise ValueError(f"Input differs from the controlled pilot: {name}")


def geometry_diagnostics(prior, reference, region):
    from scipy.stats import spearmanr
    selected = region & np.isfinite(prior) & np.isfinite(reference) & (reference > 0)
    x, y = prior[selected].astype(np.float64), reference[selected].astype(np.float64)
    if x.size < 2:
        raise ValueError("Too few pixels for geometry diagnostics")
    x_constant = bool(np.ptp(x) < 1e-8)
    y_constant = bool(np.ptp(y) < 1e-8)
    if x_constant:
        scale, offset = 0., float(y.mean())
    else:
        # Centring avoids the unstable nearly-collinear constant column in an affine fit.
        centred = x - x.mean()
        scale = float(np.dot(centred, y - y.mean()) / np.dot(centred, centred))
        offset = float(y.mean() - scale * x.mean())
    fitted = scale * x + offset
    constant = np.full_like(y, y.mean())
    rho = None if x_constant or y_constant else float(spearmanr(x, y).statistic)
    return dict(n=int(x.size), spearman=rho, prior_constant=x_constant, reference_constant=y_constant,
                reference_range_m=float(np.ptp(y)), fitted_scale=scale, fitted_offset_m=offset,
                negative_scale=scale < 0, reference_affine_mae_m=float(np.abs(fitted - y).mean()),
                reference_affine_rmse_m=float(np.sqrt(np.square(fitted - y).mean())),
                reference_constant_mae_m=float(np.abs(constant - y).mean()),
                reference_constant_rmse_m=float(np.sqrt(np.square(constant - y).mean())))
