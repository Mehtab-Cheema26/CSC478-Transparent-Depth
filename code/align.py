"""Global affine alignment (Huber) in disparity space + fusion. Methods A, B, C, C2, D from the proposal."""
import numpy as np, cv2
from scipy.optimize import least_squares
DMIN, DMAX = 0.1, 4.0          # sensor depths outside this (m) are treated as invalid (TransCG has 20 m outliers)

def valid_mask(sen): return (sen > DMIN) & (sen < DMAX)

def fit_affine(mde, sen, fit_mask, space="inv", fscale=0.05, n=30000, seed=0):
    """Fit s,b minimising Huber(s*mde + b - target) over fit_mask pixels.
    space='inv': mde is relative inverse depth (Depth Anything V2) -> target = 1/sen (disparity)
    space='depth': mde is depth-like -> target = sen."""
    idx = np.flatnonzero(fit_mask.ravel())
    if idx.size < 50: return None
    rng = np.random.default_rng(seed)
    if idx.size > n: idx = rng.choice(idx, n, replace=False)
    x = mde.ravel()[idx].astype(np.float64); y = sen.ravel()[idx].astype(np.float64)
    if space == "inv": y = 1.0 / y
    A = np.stack([x, np.ones_like(x)], 1)
    p0 = np.linalg.lstsq(A, y, rcond=None)[0]
    r = least_squares(lambda p: A @ p - y, p0, loss="huber", f_scale=fscale)
    return r.x

def apply_affine(mde, p, space="inv"):
    z = p[0] * mde + p[1]
    if space == "inv":
        return np.where(z > 1.0 / 20.0, 1.0 / np.maximum(z, 1e-6), np.nan)   # non-positive disparity -> invalid
    return np.where(z > 0, z, np.nan)

def fuse(mono_metric, sen, keep):
    out = mono_metric.copy(); out[keep] = sen[keep]; return out

def run_methods(mde, sen, mask, space="inv"):
    """mde already resized to sen.shape. mask = transparent mask used by the method (oracle or predicted)."""
    V = valid_mask(sen); Vp = V & ~mask
    res = {}
    res["A"] = np.where(V, sen, np.nan)
    inp = cv2.inpaint(np.where(V, sen, 0).astype(np.float32), (~V).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    res["B"] = np.where(inp > 0, inp, np.nan)
    pC = fit_affine(mde, sen, V, space); pD = fit_affine(mde, sen, Vp, space)
    if pC is None or pD is None: return None, None
    mC, mD = apply_affine(mde, pC, space), apply_affine(mde, pD, space)
    res["C"] = fuse(mC, sen, V)
    res["C2"] = fuse(mC, sen, Vp)
    res["D"] = fuse(mD, sen, Vp)
    return res, dict(C=pC, D=pD)


# ---------- Method E: patch-wise affine alignment (our simplified version, NOT AnchorD's factor graph) ----------
from scipy.ndimage import gaussian_filter

def _huber_irls(x, y, delta, iters=8):
    A = np.stack([x, np.ones_like(x)], 1); w = np.ones_like(x)
    p = np.linalg.lstsq(A, y, rcond=None)[0]
    for _ in range(iters):
        r = np.abs(A @ p - y); w = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-9))
        sw = np.sqrt(w)[:, None]
        p = np.linalg.lstsq(A * sw, y * sw[:, 0], rcond=None)[0]
    return p

def fit_patchwise(mde, sen, fit_mask, space="depth", patch=96, min_px=300, delta=0.05, smooth=1.0):
    """Per-patch (s,b) from trusted pixels, falling back to the global fit where a patch has too few,
    Gaussian-smoothed across the patch grid, bilinearly upsampled to full resolution. Returns (S,B) maps."""
    H, W = sen.shape
    g = fit_affine(mde, sen, fit_mask, space)
    if g is None: return None
    gh, gw = int(np.ceil(H / patch)), int(np.ceil(W / patch))
    S = np.full((gh, gw), g[0]); B = np.full((gh, gw), g[1])
    tgt = (1.0 / np.where(sen > 0, sen, 1.0)) if space == "inv" else sen
    for i in range(gh):
        for j in range(gw):
            sl = (slice(i * patch, (i + 1) * patch), slice(j * patch, (j + 1) * patch))
            m = fit_mask[sl]
            if m.sum() >= min_px:
                S[i, j], B[i, j] = _huber_irls(mde[sl][m].astype(np.float64), tgt[sl][m].astype(np.float64), delta)
    if smooth > 0: S = gaussian_filter(S, smooth, mode="nearest"); B = gaussian_filter(B, smooth, mode="nearest")
    up = lambda a: cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return up(S), up(B)

def apply_patchwise(mde, SB, space="depth"):
    z = SB[0] * mde + SB[1]
    if space == "inv": return np.where(z > 0.05, 1.0 / np.maximum(z, 1e-6), np.nan)
    return np.where(z > 0, z, np.nan)

def run_patchwise(mde, sen, mask, space="depth", **kw):
    """E0: patch fit on V (unmasked) ; E: patch fit on V' (mask-aware). Both keep sensor only on V'."""
    V = valid_mask(sen); Vp = V & ~mask
    out = {}
    for name, fm in (("E0", V), ("E", Vp)):
        SB = fit_patchwise(mde, sen, fm, space, **kw)
        if SB is None: return None
        out[name] = fuse(apply_patchwise(mde, SB, space), sen, Vp)
    return out
