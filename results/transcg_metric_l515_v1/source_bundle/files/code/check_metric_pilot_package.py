"""Verify a privately transferred pilot-tool archive before lab execution (stdlib only)."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    record = json.loads((ROOT / "PRIVATE_PILOT_PACKAGE.json").read_text())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if commit != record["base_commit"]:
        raise ValueError("Different base commit; preserve this checkout and use the documented local clone")
    for name, digest in record["files"].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Transferred tool file is missing or changed: {name}")
    print(f"PASS: private pilot package, {len(record['files'])} file hashes and base commit verified; no inference started")


if __name__ == "__main__":
    main()
