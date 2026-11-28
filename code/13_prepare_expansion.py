"""Prepare and acquire an isolated 52-scene subset using HTTP ZIP ranges.

--prepare freezes the frame list and protocol from ZIP indexes, without image downloads.
--plan shows the frozen selection. --download obtains its original PNGs. --verify checks them offline.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import zipfile

from expansion_protocol import (DATA_DIRECTORY, MANIFEST_PATH, OUTPUT_NAME, PILOT_SHA256,
                                PROTOCOL_PATH, SETTINGS, json_digest, load_protocol,
                                pilot_snapshot, read_rows, save_new_json, verify_pilot)

spec = importlib.util.spec_from_file_location("acquire", Path(__file__).with_name("12_acquire_transcg.py"))
acquire = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acquire)
ROOT = Path(__file__).resolve().parent.parent
SEED = 20261128
VIEWS_PER_SCENE = 10


def frame_names(scene, idx, cam):
    return [f"transcg/scene{scene}/{idx}/{name}" for name in
            (f"rgb{cam}.png", f"depth{cam}.png", f"depth{cam}-gt.png", f"depth{cam}-gt-mask.png")]


def available_frames(archive, scenes):
    found = {}
    pattern = re.compile(r"(?:^|/)transcg/scene(\d+)/(\d+)/(rgb[12]\.png|depth[12](?:-gt|-gt-mask)?\.png)$")
    for info in archive.infolist():
        match = pattern.search(info.filename)
        if not match or int(match[1]) not in scenes:
            continue
        scene, idx, filename = int(match[1]), int(match[2]), match[3]
        cam = int(filename[3] if filename.startswith("rgb") else filename[5])
        found.setdefault((scene, idx, cam), set()).add(filename)
    return {key for key, names in found.items()
            if {PurePosixPath(name).name for name in frame_names(*key)} <= names}


def choose_views(candidates, required, count, seed):
    """Fill the widest remaining gaps in viewpoint-index coverage, with seeded ties."""
    candidates = set(candidates)
    required = set(required)
    if len(required) > count or len(candidates | required) < count:
        raise ValueError("Insufficient eligible viewpoints for the frozen count")
    rng = random.Random(seed)
    chosen = set(required)
    if not chosen:
        chosen.add(rng.choice(sorted(candidates)))
    while len(chosen) < count:
        remaining = candidates - chosen
        distances = {view: min(abs(view - selected) for selected in chosen) for view in remaining}
        largest = max(distances.values())
        chosen.add(rng.choice(sorted(view for view, distance in distances.items() if distance == largest)))
    return sorted(chosen)


def select_frames(available, pilot, scenes, views=VIEWS_PER_SCENE):
    pilot_keys = {(row["scene"], row["idx"], row["cam"]) for row in pilot}
    if not pilot_keys <= available:
        raise ValueError("A pilot frame is absent from the source archives")
    rows = []
    for scene in sorted(scenes):
        required = {idx for s, idx, cam in pilot_keys if s == scene}
        paired = {idx for s, idx, cam in available if s == scene and (s, idx, 3 - cam) in available}
        selected = choose_views(paired, required, views, SEED + scene)
        for idx in selected:
            rows.extend(dict(scene=scene, idx=idx, cam=cam) for cam in (1, 2) if (scene, idx, cam) in available)
    return rows


def wanted_files(rows):
    groups = {"info": {"transcg/metadata.json": Path(DATA_DIRECTORY) / "metadata.json"}}
    for row in rows:
        scene, idx, cam = (row[name] for name in ("scene", "idx", "cam"))
        key = (scene - 1) // 10 + 1
        for relative in frame_names(scene, idx, cam):
            groups.setdefault(key, {})[relative] = Path("data_expansion_52") / relative
    return groups


def entry_signature(selected):
    return json_digest([(name, info.file_size, info.CRC) for name, info in sorted(selected.items())])


def describe_archive(reader, selected):
    return dict(archive_bytes=reader.size, selected_files=len(selected),
                extracted_bytes=sum(info.file_size for info in selected.values()),
                compressed_bytes=sum(info.compress_size for info in selected.values()),
                selected_signature=entry_signature(selected))


def prepare(root):
    pilot = read_rows(root / "manifest.json")
    if hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest() != PILOT_SHA256:
        raise ValueError("Unexpected pilot manifest")
    snapshot = pilot_snapshot(root)
    opened = []
    try:
        info_reader = acquire.RangeReader(acquire.archive_url("info", "huggingface"))
        opened.append(("info", info_reader, None))
        info_archive = zipfile.ZipFile(info_reader)
        opened[-1] = ("info", info_reader, info_archive)
        metadata_entries = acquire.select_entries(info_archive, {"transcg/metadata.json": Path("metadata.json")})
        info = metadata_entries["transcg/metadata.json"]
        if info_reader.size != acquire.OFFICIAL_SIZES["info"] or (info.file_size, info.compress_size) != (1607, 523):
            raise ValueError("Metadata archive differs from the previously verified source")
        metadata = json.loads(info_archive.read(info))
        scenes = set(metadata["test"])
        pilot_scenes = {row["scene"] for row in pilot}
        if len(scenes) != 52 or len(pilot_scenes) != 13 or not pilot_scenes <= scenes:
            raise ValueError("Expected 52 test scenes including the 13 pilot scenes")
        available = set()
        for key in sorted({(scene - 1) // 10 + 1 for scene in scenes}):
            print(f"Reading archive {key} index", flush=True)
            reader = acquire.RangeReader(acquire.archive_url(key, "huggingface"))
            opened.append((key, reader, None))
            archive = zipfile.ZipFile(reader)
            opened[-1] = (key, reader, archive)
            available |= available_frames(archive, scenes)
        rows = select_frames(available, pilot, scenes)
        groups = wanted_files(rows)
        archives = {}
        for key, reader, archive in opened:
            selected = acquire.select_entries(archive, groups[key])
            archives[str(key)] = describe_archive(reader, selected)
        protocol = dict(schema=1, experiment="transcg52_20261128", settings=SETTINGS,
                        manifest_path=MANIFEST_PATH, manifest_sha256=json_digest(rows),
                        pilot_manifest_sha256=PILOT_SHA256, output_name=OUTPUT_NAME,
                        data_directory=DATA_DIRECTORY, seed=SEED, viewpoints_per_scene=VIEWS_PER_SCENE,
                        selection="Preserve pilot viewpoints and fill gaps in eligible paired-camera viewpoint indices",
                        test_scenes=sorted(scenes), pilot_scenes=sorted(pilot_scenes),
                        new_scenes=sorted(scenes - pilot_scenes), frames=len(rows),
                        source_page=acquire.SOURCE_PAGE, mirror_repo=acquire.MIRROR_REPO,
                        mirror_revision=acquire.MIRROR_REVISION, archives=archives,
                        protected_pilot_files=snapshot)
        verify_pilot(root, snapshot)
        save_new_json(root / MANIFEST_PATH, rows)
        save_new_json(root / PROTOCOL_PATH, protocol)
        print_plan(protocol, rows)
    finally:
        for _, reader, archive in reversed(opened):
            if archive is not None:
                archive.close()
            reader.close()


def print_plan(protocol, rows):
    total = sum(item["extracted_bytes"] for item in protocol["archives"].values())
    new_frames = sum(row["scene"] in protocol["new_scenes"] for row in rows)
    print(f"Frozen selection: {len(rows)} camera frames, 52 scenes, {new_frames} frames in the 39 new scenes", flush=True)
    print(f"Selected original files: {len(rows) * 4 + 1}; extracted size {total / 1e9:.4f} GB", flush=True)
    print(json.dumps(protocol["settings"], indent=2), flush=True)


def download(root, protocol, rows, max_gb):
    groups = wanted_files(rows)
    receipt_path = root / "results/expanded_52/dataset_acquisition.json"
    total = sum(item["extracted_bytes"] for item in protocol["archives"].values())
    if total > max_gb * 1e9:
        raise ValueError(f"Frozen subset exceeds the {max_gb} GB download budget")
    if shutil.disk_usage(root).free < total + 128 * 1024 * 1024:
        raise OSError("Insufficient filesystem space for the selected data")
    inventory = []
    for key, wanted in groups.items():
        with acquire.RangeReader(acquire.archive_url(key, "huggingface")) as reader:
            with zipfile.ZipFile(reader) as archive:
                selected = acquire.select_entries(archive, wanted)
                if describe_archive(reader, selected) != protocol["archives"][str(key)]:
                    raise ValueError(f"Archive {key} differs from the frozen selection")
                for name, info in sorted(selected.items(), key=lambda item: item[1].header_offset):
                    destination = acquire.destination_for(root, wanted[name])
                    if not acquire.crc_matches(destination, info):
                        if destination.exists():
                            raise ValueError(f"Existing data differs and is preserved: {destination}")
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        temporary = destination.with_suffix(destination.suffix + ".download")
                        with temporary.open("xb") as output:
                            try:
                                with archive.open(info) as source:
                                    shutil.copyfileobj(source, output, length=1024 * 1024)
                                output.close()
                                if not acquire.crc_matches(temporary, info):
                                    raise ValueError(f"Checksum mismatch: {name}")
                                # The temporary suffix does not identify the original file type.
                                if destination.suffix == ".png":
                                    acquire.png_header(temporary)
                                else:
                                    json.loads(temporary.read_text())
                                temporary.replace(destination)
                            except BaseException:
                                output.close()
                                temporary.unlink(missing_ok=True)
                                raise
                    acquire.check_content(destination)
                    inventory.append(dict(path=wanted[name].as_posix(), size=info.file_size,
                                          zip_crc32=f"{info.CRC:08x}"))
                    if len(inventory) % 32 == 0:
                        print(f"[{len(inventory)}/{len(rows) * 4 + 1}] verified original files", flush=True)
    verify_pilot(root, protocol["protected_pilot_files"])
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(protocol_sha256=json_digest(protocol), files=inventory, frames=len(rows))
    temporary = receipt_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(receipt_path)
    print(f"Complete: {len(inventory)} original files verified. {receipt_path}", flush=True)


def verify_data(root, protocol, rows):
    receipt = json.loads((root / "results/expanded_52/dataset_acquisition.json").read_text())
    wanted = {path.as_posix() for group in wanted_files(rows).values() for path in group.values()}
    if (receipt["protocol_sha256"] != json_digest(protocol) or len(receipt["files"]) != len(wanted)
            or {item["path"] for item in receipt["files"]} != wanted):
        raise ValueError("Acquisition receipt differs from the frozen plan")
    for item in receipt["files"]:
        path = acquire.destination_for(root, Path(item["path"]))
        info = zipfile.ZipInfo()
        info.file_size = item["size"]
        info.CRC = int(item["zip_crc32"], 16)
        if not acquire.crc_matches(path, info):
            raise ValueError(f"Data checksum/size mismatch: {path}")
        acquire.check_content(path)
    verify_pilot(root, protocol["protected_pilot_files"])
    print(f"Verified {len(wanted)} original files and protected pilot artifacts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--max-gb", type=float, default=5.0)
    args = parser.parse_args()
    root = args.root.resolve()
    if not 0 < args.max_gb < float("inf"):
        parser.error("--max-gb must be positive and finite")
    if args.prepare:
        prepare(root)
        return
    protocol, rows = load_protocol(root, root / PROTOCOL_PATH)
    if args.download:
        download(root, protocol, rows, args.max_gb)
    elif args.verify:
        verify_data(root, protocol, rows)
    else:
        print_plan(protocol, rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(str(error))
