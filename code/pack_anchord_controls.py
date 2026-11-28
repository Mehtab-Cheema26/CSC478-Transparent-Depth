"""Build lab_controls.zip: everything run_anchord_controls.sh needs, unpacked into its own lab_controls/ folder."""
import glob, os, zipfile
from common import ROOT

out = os.path.join(ROOT, "lab_controls.zip")
TEXT = (".py", ".sh", ".json", ".csv")


def add(z, path, arc):
    with open(path, "rb") as f:
        data = f.read()
    if path.endswith(TEXT):
        data = data.replace(b"\r\n", b"\n")   # bash on Ubuntu fails on Windows line endings
    z.writestr(f"lab_controls/{arc}", data)


with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(glob.glob(os.path.join(ROOT, "code", "*.py"))):
        add(z, p, f"code/{os.path.basename(p)}")
    add(z, os.path.join(ROOT, "code", "run_anchord_controls.sh"), "run_anchord_controls.sh")
    add(z, os.path.join(ROOT, "manifest.json"), "manifest.json")
    for name in ("smoke_frames.json", "empty_frames.json"):
        add(z, os.path.join(ROOT, "controls", "pilot_masks", name), f"controls/pilot_masks/{name}")
    for name in ("gdino_sam2_glass_dilate3", "gdino_sam2_glass"):
        for p in sorted(glob.glob(os.path.join(ROOT, "masks", name, "*"))):
            add(z, p, f"masks/{name}/{os.path.basename(p)}")
    count = len(z.namelist())
print(f"wrote {out}: {count} files, {os.path.getsize(out) / 1024:.0f} KB")
