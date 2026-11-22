import os, sys, time, json, numpy as np
os.environ["JAX_ENABLE_X64"]="true"; os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
from common import *
from anchord import AnchorD
r = json.load(open(os.path.join(ROOT,"manifest.json")))[0]; print(r)
fr = load_frame(r["scene"], r["idx"], r["cam"])
sen = fr["sen"].copy(); sen[sen==0] = np.nan
T = fr["mask"] & (fr["gt"]>0)
H,W = sen.shape; a = AnchorD(width=W, height=H, mde_device="cpu")
for name, s in [("F", sen), ("G", np.where(fr["mask"], np.nan, sen))]:
    t=time.time(); p = np.asarray(a.predict_from_rgb(rgb=fr["rgb"], sensor_depth=s))
    print(name, f"{time.time()-t:.1f}s", metrics(p, fr["gt"], T))
print("A raw", metrics(np.nan_to_num(fr["sen"]), fr["gt"], T))
