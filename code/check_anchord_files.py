"""Before the control checks start: confirm every scene file and cached DA3 prediction they need exists.
Usage: python check_anchord_files.py DATA_ROOT CACHE_DIR SCALE"""
import json, os, sys
from common import ROOT

data, cache, scale = sys.argv[1], sys.argv[2], float(sys.argv[3])
frames = set()
for name in ("smoke_frames.json", "empty_frames.json"):
    with open(os.path.join(ROOT, "controls", "pilot_masks", name)) as f:
        frames |= {(int(r["scene"]), int(r["idx"]), int(r["cam"])) for r in json.load(f)}
missing = []
for scene, idx, cam in sorted(frames):
    base = os.path.join(data, f"scene{scene}", str(idx))
    paths = [os.path.join(base, n) for n in (f"rgb{cam}.png", f"depth{cam}.png", f"depth{cam}-gt.png", f"depth{cam}-gt-mask.png")]
    paths.append(os.path.join(cache, "DA3MONO-LARGE", f"{scene}_{idx}_{cam}_s{scale}.npy"))
    missing += [p for p in paths if not os.path.isfile(p)]
if missing:
    raise SystemExit(f"{len(missing)} needed files are missing, for example:\n  " + "\n  ".join(missing[:5]))
print(f"all files present for {len(frames)} frames")
