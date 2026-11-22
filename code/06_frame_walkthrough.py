"""Run all methods on one L515 frame (DA3 cache + AnchorD on CPU) and save arrays for plotting."""
import os, numpy as np
os.environ["JAX_ENABLE_X64"]="true"; os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
from common import *; from align import *
from anchord import AnchorD
S, I, C = 41, 216, 2
fr = load_frame(S, I, C); sen, gt, mask = fr["sen"], fr["gt"], fr["mask"]
mde = np.load(os.path.join(CACHE, "DA3MONO-LARGE", f"{S}_{I}_{C}.npy"))
res, _ = run_methods(mde, sen, mask, "depth"); res.update(run_patchwise(mde, sen, mask, "depth"))
H, W = sen.shape; a = AnchorD(width=W, height=H, mde_device="cpu")
s = np.where((sen > 0) & (sen < 20), sen, np.nan).astype(np.float32)
res["F"] = np.asarray(a.predict(mde_depth=mde, sensor_depth=s))
res["G"] = np.asarray(a.predict(mde_depth=mde, sensor_depth=np.where(mask, np.nan, s).astype(np.float32)))
np.savez_compressed(os.path.join(ROOT, "results", "figures", "frame.npz"), rgb=fr["rgb"], sen=sen, gt=gt, mask=mask, mde=mde, **res)
T = mask & (gt > 0)
for k, v in res.items(): print(k, metrics(v, gt, T))
