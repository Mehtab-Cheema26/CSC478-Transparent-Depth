"""Build lab_package/ (+ zip): only manifest frames, metadata, code, setup script. Run locally."""
import os, json, shutil
from common import *
P = os.path.join(ROOT, "lab_package"); shutil.rmtree(P, ignore_errors=True)
for r in json.load(open(os.path.join(ROOT, "manifest.json"))):
    src = os.path.join(scene_dir(r["scene"]), str(r["idx"]))
    dst = os.path.join(P, "transcg-data", "transcg", f"scene{r['scene']}", str(r["idx"])); os.makedirs(dst, exist_ok=True)
    for n in (f"rgb{r['cam']}.png", f"depth{r['cam']}.png", f"depth{r['cam']}-gt.png", f"depth{r['cam']}-gt-mask.png"):
        shutil.copy(os.path.join(src, n), dst)
os.makedirs(os.path.join(P, "transcg-info", "transcg"), exist_ok=True)
shutil.copy(META, os.path.join(P, "transcg-info", "transcg", "metadata.json")); shutil.copy(os.path.join(ROOT, "manifest.json"), P)
shutil.copytree(os.path.dirname(__file__), os.path.join(P, "code"), ignore=shutil.ignore_patterns("__pycache__"))
open(os.path.join(P, "setup_lab.sh"), "w", newline="\n").write('''#!/bin/bash
# Run once in lab_package/. Needs python3.12 (or conda) and an NVIDIA driver. Check CUDA with nvidia-smi.
set -e
python3.12 -m venv venv && source venv/bin/activate
pip install -U pip
CUDA_TAG=${1:-cu126}   # pass cu121/cu124/cu126 to match nvidia-smi
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/$CUDA_TAG
pip install "jax[cuda12]==0.7.1"
mkdir -p third_party && cd third_party
git clone https://github.com/robot-learning-freiburg/AnchorD.git
pip install -e "AnchorD[rgb]"
cd ..
pip install pandas scipy matplotlib tabulate tqdm opencv-python
python -c "import jax,torch;print(jax.devices(), torch.cuda.is_available())"
''')
shutil.make_archive(os.path.join(ROOT, "lab_package"), "zip", P); print("packed", sum(len(f) for _,_,f in os.walk(P)), "files")
