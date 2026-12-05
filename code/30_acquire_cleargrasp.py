"""Acquire only the manifest's ClearGrasp files from the verified official archive.

Existing matching extracted files are reused without downloading anything.
Otherwise download the 1.81 GB archive, verify its supplied SHA-256, and extract
only the manifest files and camera calibration. No tar.extract calls are used.
"""
import argparse
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import urllib.request

import cleargrasp_data as cg
import cleargrasp_masks as cm

URL = "https://storage.googleapis.com/cleargrasp/cleargrasp-dataset-test-val.tar"
ARCHIVE_SHA256 = "7a420da2821835d071db33d61f562e1f350ec2455b50e031ec44eac3dac40acb"


def wanted_files(manifest_path):
    import json
    manifest = json.loads(Path(manifest_path).read_text())
    wanted = {}
    for row in cm.read_manifest(manifest_path):
        for kind, suffix in cg.FILES.items():
            wanted[f"{row['split']}/{row['camera']}/{row['id']}-{suffix}"] = row["sha256"][kind]
    for folder, digest in manifest["intrinsics_sha256"].items():
        wanted[f"{folder}/camera_intrinsics.yaml"] = digest
    return wanted


def member_key(name):
    parts = PurePosixPath(name).parts
    if ".." in parts or PurePosixPath(name).is_absolute():
        return None
    for index, part in enumerate(parts):
        if part in ("real-test", "real-val"):
            return "/".join(parts[index:])
    return None


def acquire(archive, root, wanted):
    missing = []
    for relative, digest in wanted.items():
        destination = root / relative
        if destination.exists():
            if not destination.is_file() or cm.sha256(destination) != digest:
                raise ValueError(f"Existing dataset file differs; not overwriting: {destination}")
        else:
            missing.append(relative)
    if not missing:
        print(f"PASS: all {len(wanted)} existing dataset files match; no download needed", flush=True)
        return
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(archive.suffix + ".part")
        offset = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-"} if offset else {})
        with urllib.request.urlopen(request, timeout=90) as response:
            append = offset > 0 and response.status == 206
            if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError("Download resume returned the wrong range")
            total = offset if append else 0
            reported = total
            with partial.open("ab" if append else "wb") as target:
                while block := response.read(1024 * 1024):
                    target.write(block)
                    total += len(block)
                    if total - reported >= 64 * 1024 * 1024:
                        print(f"Downloaded {total / 1e9:.2f} GB", flush=True)
                        reported = total
        if cm.sha256(partial) != ARCHIVE_SHA256:
            raise ValueError(f"Downloaded archive SHA-256 differs; retained for investigation: {partial}")
        partial.replace(archive)
    if cm.sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("Archive differs from teammate's supplied SHA-256; nothing extracted")
    print("PASS: official archive SHA-256", flush=True)
    missing = set(missing)
    seen = set()
    with tarfile.open(archive, "r:*") as source:
        for member in source:
            key = member_key(member.name)
            if key not in wanted or key not in missing:
                continue
            if key in seen or not member.isfile():
                raise ValueError(f"Duplicate or non-regular dataset member: {member.name}")
            seen.add(key)
            destination = root / key
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".part")
            with source.extractfile(member) as original, temporary.open("wb") as target:
                shutil.copyfileobj(original, target)
            if cm.sha256(temporary) != wanted[key]:
                raise ValueError(f"Extracted member differs from manifest: {key}")
            temporary.replace(destination)
            if len(seen) % 50 == 0:
                print(f"[{len(seen)}/{len(missing)}] extracted and verified", flush=True)
    if seen != missing:
        raise ValueError(f"Archive lacks manifest files: {sorted(missing - seen)[:5]}")
    print(f"COMPLETE: {len(wanted)} verified files under {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=cm.ROOT / "data_cleargrasp")
    parser.add_argument("--archive", type=Path, default=cm.ROOT / "downloads/cleargrasp-dataset-test-val.tar")
    args = parser.parse_args()
    acquire(args.archive.resolve(), args.data_root.resolve(), wanted_files(cm.ROOT / "cleargrasp_manifest.json"))


if __name__ == "__main__":
    main()
