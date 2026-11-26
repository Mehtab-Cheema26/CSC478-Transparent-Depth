"""Build lab_update.zip (code only, no data) to drop into the existing lab_package folder. Run locally."""
import os, glob, zipfile
from common import ROOT

CODE = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(ROOT, "lab_update.zip")
files = sorted(glob.glob(os.path.join(CODE, "*.py")) + glob.glob(os.path.join(CODE, "*.sh")))


def unix_bytes(path):
    with open(path, "rb") as f:
        return f.read().replace(b"\r\n", b"\n")   # bash on Ubuntu fails on Windows line endings


with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.writestr(f"lab_update/code/{os.path.basename(p)}", unix_bytes(p))
    z.writestr("lab_update/run_lab.sh", unix_bytes(os.path.join(CODE, "run_lab.sh")))
print(f"wrote {out}: {len(files)} code files + run_lab.sh, {os.path.getsize(out) / 1024:.0f} KB")
