"""Fetch only manifest-selected TransCG PNGs from the official ZIPs or a mirror.

Python 3.10+ standard library only. Default/--plan inspects remote ZIP indexes
without saving data. --download saves the subset; --verify checks it offline.
No full archive is downloaded and manifest.json is never written.
Use --source huggingface if the official Google Drive download limit is reached.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib


SOURCE_PAGE = "https://graspnet.net/transcg"
DRIVE_IDS = {
    5: "1sMt8pbiVTU4J2YCdN31ZV3BY6m4ywX9O",
    10: "1usAWlEJ0PE9gdgQb7CKo9CgkWOFr-Ms0",
    "info": "18LkbelKNTURF-8f8N-ykzs79FJ013knH",
}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GB = 1_000_000_000
MAX_MEMBER = 32 * 1024 * 1024
MIRROR_REPO = "https://huggingface.co/datasets/fusinjay/transcg"
MIRROR_REVISION = "f667995c1d6dfc5438006f24bf05eae0e7d74ea9"
# Independently measured from the official ZIPs before Google's download limit.
OFFICIAL_SIZES = {5: 14677886711, 10: 16613312251, "info": 156511163}
OFFICIAL_SELECTION = {
    5: (272, 135423591, 121625966),
    10: (336, 196171967, 181903917),
    "info": (1, 1607, 523),
}


class RangeReader(io.RawIOBase):
    """Seekable HTTP reader; refuses servers that ignore byte ranges.

    ZIP64 handling is delegated to zipfile. At most one fetched block is cached
    in RAM. Responses are bounded even if a server returns an HTML error page.
    """

    def __init__(self, url):
        super().__init__()
        self.url = url
        self.position = 0
        self.size = None
        self.transferred = 0
        self.cache_start = 0
        self.cache = self.fetch(0, 31)
        if self.cache[:4] != b"PK\x03\x04":
            raise ValueError("Download is not a ZIP (possibly a Drive login/quota page)")

    def fetch(self, start, end):
        for attempt in range(4):
            try:
                request = urllib.request.Request(self.url, headers={
                    "Range": f"bytes={start}-{end}",
                    "Accept-Encoding": "identity",
                    "User-Agent": "CSC478-TransCG-subset/1.0",
                })
                with urllib.request.urlopen(request, timeout=90) as response:
                    actual = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", actual)
                    if response.status != 206 or not match:
                        raise OSError(
                            "Server did not honor Range (HTTP "
                            f"{response.status}). Refusing a full download. "
                            "The host may require login or have reached a download limit. "
                            "For Google Drive failures, try --source huggingface."
                        )
                    first, last, total = map(int, match.groups())
                    if (first, last) != (start, end) or (self.size is not None and total != self.size):
                        raise ValueError("Unexpected byte range or archive size changed")
                    payload = response.read(end - start + 2)
                    if len(payload) != end - start + 1:
                        raise OSError("Truncated or oversized HTTP range response")
                    self.size = total
                    self.transferred += len(payload)
                    return payload
            except (OSError, urllib.error.URLError) as exc:
                if attempt == 3:
                    raise OSError(f"Range {start}-{end} failed after 4 attempts: {exc}") from exc
                time.sleep(2 ** attempt)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek mode")
        position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if position < 0:
            raise ValueError("Negative seek")
        self.position = position
        return position

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, max(0, self.size - self.position))
        if not size:
            return b""
        if size > 64 * 1024 * 1024:
            raise ValueError("Refusing an unexpectedly large single range read")
        offset = self.position - self.cache_start
        if offset < 0 or offset + size > len(self.cache):
            self.cache_start = self.position
            end = min(self.size - 1, self.position + max(size, 65536) - 1)
            self.cache = self.fetch(self.position, end)
            offset = 0
        data = self.cache[offset:offset + size]
        self.position += len(data)
        return data


def drive_url(key):
    return ("https://drive.usercontent.google.com/download?export=download"
            f"&confirm=t&id={DRIVE_IDS[key]}")


def archive_url(key, source):
    if source == "google":
        return drive_url(key)
    filename = "transcg-info.zip" if key == "info" else f"transcg-data-{key}.zip"
    return f"{MIRROR_REPO}/resolve/{MIRROR_REVISION}/{filename}"


def load_manifest(path):
    raw = path.read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != 152:
        raise ValueError("Expected the existing 152-frame manifest; refusing a different selection")
    keys = set()
    for row in rows:
        key = tuple(row.get(name) for name in ("scene", "idx", "cam"))
        if (any(type(x) is not int for x in key) or key[0] < 1 or key[1] < 0
                or key[2] not in (1, 2) or key in keys):
            raise ValueError(f"Invalid or duplicate manifest frame: {row}")
        if (key[0] - 1) // 10 + 1 not in DRIVE_IDS:
            raise ValueError(f"Scene {key[0]} is outside the two expected archives")
        keys.add(key)
    return rows, hashlib.sha256(raw).hexdigest()


def required_files(rows):
    groups = {}
    for row in rows:
        scene, idx, cam = (row[k] for k in ("scene", "idx", "cam"))
        archive = (scene - 1) // 10 + 1
        for name in (f"rgb{cam}.png", f"depth{cam}.png", f"depth{cam}-gt.png", f"depth{cam}-gt-mask.png"):
            relative = f"transcg/scene{scene}/{idx}/{name}"
            groups.setdefault(archive, {})[relative] = Path(f"transcg-data-{archive}") / relative
    groups["info"] = {"transcg/metadata.json": Path("transcg-info/transcg/metadata.json")}
    return groups


def png_header(path):
    with path.open("rb") as source:
        header = source.read(33)
    if (len(header) != 33 or header[:8] != PNG_SIGNATURE
            or header[8:16] != b"\x00\x00\x00\x0dIHDR"):
        raise ValueError(f"Invalid PNG header: {path}")
    width, height = struct.unpack(">II", header[16:24])
    if (width, height) != (1280, 720):
        raise ValueError(f"Unexpected PNG dimensions {(width, height)}: {path}")


def check_content(path):
    if path.suffix == ".png":
        png_header(path)
    else:
        metadata = json.loads(path.read_text())
        if not isinstance(metadata, dict) or "test" not in metadata:
            raise ValueError(f"Invalid dataset metadata: {path}")


def crc_matches(path, info):
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    crc = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            crc = zlib.crc32(block, crc)
    return crc & 0xffffffff == info.CRC


def select_entries(archive, wanted):
    selected = {}
    for info in archive.infolist():
        # Accept the official transcg/ prefix, with an optional outer directory.
        parts = PurePosixPath(info.filename).parts
        if "transcg" not in parts or ".." in parts or "\\" in info.filename:
            continue
        relative = "/".join(parts[parts.index("transcg"):])
        if relative not in wanted:
            continue
        if relative in selected:
            raise ValueError(f"Duplicate ZIP entry: {relative}")
        if info.flag_bits & 1 or not 0 < info.file_size <= MAX_MEMBER:
            raise ValueError(f"Encrypted, empty or unexpectedly large member: {relative}")
        selected[relative] = info
    missing = wanted.keys() - selected.keys()
    if missing:
        raise ValueError(f"Archive is missing {len(missing)} required files: {sorted(missing)[:4]}")
    return selected


def destination_for(root, relative):
    destination = root / relative
    if not destination.resolve().is_relative_to(root):
        raise ValueError(f"Output escapes project directory through a symlink: {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Inspect indexes and print exact subset sizes (default)")
    mode.add_argument("--download", action="store_true", help="Download only required files")
    mode.add_argument("--verify", action="store_true", help="Offline coverage and PNG header/metadata checks")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--source", choices=("google", "huggingface"), default="google",
                        help="Official Google Drive (default) or public unofficial archive mirror")
    parser.add_argument("--max-subset-gb", type=float, default=2.0,
                        help="Maximum total subset size in decimal GB (default 2); not an account-quota check")
    args = parser.parse_args()
    if not 0 < args.max_subset_gb < float("inf"):
        parser.error("--max-subset-gb must be a positive finite number")
    root = args.root.resolve()
    manifest = root / "manifest.json"
    rows, manifest_hash = load_manifest(manifest)
    groups = required_files(rows)
    print(f"Manifest: {len(rows)} frames, {len({r['scene'] for r in rows})} scenes, SHA256 {manifest_hash}", flush=True)
    print("Required: 608 PNGs + dataset metadata. Manifest will not be modified.", flush=True)
    if args.verify:
        errors = []
        for wanted in groups.values():
            for relative in wanted.values():
                path = destination_for(root, relative)
                try:
                    check_content(path)
                except (OSError, ValueError) as exc:
                    errors.append(str(exc))
        if errors:
            raise ValueError(f"{len(errors)} files missing/invalid:\n" + "\n".join(errors[:12]))
        print("Verified 608 full-resolution PNG headers and metadata (offline; use --download for ZIP CRC verification).")
        return

    print(f"Download host: {args.source}" +
          (f" (unofficial mirror, revision {MIRROR_REVISION})" if args.source == "huggingface" else " (official)"), flush=True)

    opened = []
    total_size = 0
    compressed = 0
    existing = 0
    largest = 0
    try:
        for key, wanted in groups.items():
            reader = RangeReader(archive_url(key, args.source))
            opened.append((reader, None, None, None))
            archive = zipfile.ZipFile(reader)
            selected = select_entries(archive, wanted)
            opened[-1] = (reader, archive, selected, wanted)
            size = sum(i.file_size for i in selected.values())
            packed = sum(i.compress_size for i in selected.values())
            if args.source == "huggingface":
                measured = (len(selected), size, packed)
                if reader.size != OFFICIAL_SIZES[key] or measured != OFFICIAL_SELECTION[key]:
                    raise ValueError(f"Mirror archive {key} differs from the measured official archive/subset sizes")
            total_size += size
            compressed += packed
            largest = max(largest, max(i.file_size for i in selected.values()))
            valid = sum(i.file_size for name, i in selected.items()
                        if crc_matches(destination_for(root, wanted[name]), i))
            existing += valid
            print(f"Archive {key}: {reader.size / GB:.3f} GB remote; "
                  f"select {len(selected)} files, {size / GB:.4f} GB extracted, "
                  f"{packed / GB:.4f} GB compressed; {valid / GB:.4f} GB already verified", flush=True)
        needed = total_size - existing
        print(f"Subset total: {total_size / GB:.4f} GB; selected compressed payload: {compressed / GB:.4f} GB", flush=True)
        print(f"Additional data: {needed / GB:.4f} GB + at most {largest / GB:.4f} GB temporary file.", flush=True)
        print("No full ZIP is saved. Filesystem free space does not establish the account's 30 GB quota.", flush=True)
        if total_size > args.max_subset_gb * GB:
            raise ValueError(f"Subset exceeds --max-subset-gb {args.max_subset_gb}")
        if not args.download:
            print("Plan only: no dataset files saved. Review account usage before --download.")
            return
        if shutil.disk_usage(root).free < needed + largest + 128 * 1024 * 1024:
            raise OSError("Insufficient filesystem free space for subset and temporary-file margin")

        count = 0
        inventory = []
        for reader, archive, selected, wanted in opened:
            for name, info in sorted(selected.items(), key=lambda pair: pair[1].header_offset):
                destination = destination_for(root, wanted[name])
                if crc_matches(destination, info):
                    check_content(destination)
                    status = "reused"
                else:
                    if destination.exists():
                        raise ValueError(f"Existing file differs from source ZIP; preserved: {destination}. Move it aside and rerun.")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    # Exclusive creation avoids collisions with another running downloader.
                    temporary = destination.with_name(destination.stem + ".download" + destination.suffix)
                    try:
                        with temporary.open("xb") as output:
                            try:
                                with archive.open(info) as source:
                                    shutil.copyfileobj(source, output, length=1024 * 1024)
                            except BaseException:
                                output.close()
                                temporary.unlink()
                                raise
                        try:
                            if not crc_matches(temporary, info):
                                raise ValueError(f"ZIP checksum/size mismatch: {name}")
                            check_content(temporary)
                            os.replace(temporary, destination)
                        except BaseException:
                            temporary.unlink(missing_ok=True)
                            raise
                    except FileExistsError as exc:
                        raise FileExistsError(f"Temporary file exists: {temporary}. Check for another run; otherwise move it aside and retry.") from exc
                    status = "saved"
                count += 1
                inventory.append({"path": wanted[name].as_posix(), "size": info.file_size, "zip_crc32": f"{info.CRC:08x}"})
                if count % 16 == 0 or count == 609:
                    print(f"[{count}/609] {status}: {wanted[name]}", flush=True)
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != manifest_hash:
            raise ValueError("Manifest changed during download; output selection refers to its initial hash")
        report = root / "results" / "dataset_acquisition.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({
            "source": SOURCE_PAGE, "drive_ids": {str(k): v for k, v in DRIVE_IDS.items()},
            "download_host": args.source,
            "mirror_revision": MIRROR_REVISION if args.source == "huggingface" else None,
            "manifest_sha256": manifest_hash, "frames": len(rows), "files": inventory,
            "subset_bytes": total_size, "range_bytes_received": sum(r.transferred for r, *_ in opened),
        }, indent=2) + "\n")
        print(f"Complete: 608 PNGs + metadata verified against ZIP CRCs. Receipt: {report}", flush=True)
    finally:
        for reader, archive, *_ in opened:
            if archive is not None:
                archive.close()
            reader.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(str(error))
