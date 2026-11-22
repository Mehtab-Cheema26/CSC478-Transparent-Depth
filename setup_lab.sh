#!/bin/bash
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
