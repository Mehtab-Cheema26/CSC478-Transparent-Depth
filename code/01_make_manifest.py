"""Week 1: pick a reproducible subset of the official TransCG TEST split from the scenes we downloaded."""
import json, os, random, sys
from common import *
PER_SCENE = int(sys.argv[1]) if len(sys.argv) > 1 else 6
random.seed(0); rows = []
for s in test_scenes_on_disk():
    frames = sorted(int(f) for f in os.listdir(scene_dir(s)) if f.isdigit())
    for i in random.sample(frames, min(PER_SCENE, len(frames))):
        for cam in (1, 2):
            if os.path.exists(os.path.join(scene_dir(s), str(i), f"rgb{cam}.png")):
                rows.append(dict(scene=s, idx=i, cam=cam))
json.dump(rows, open(os.path.join(ROOT, "manifest.json"), "w"))
print(len(rows), "frames from scenes", test_scenes_on_disk())
