"""Offline integration checks for selective acquisition; no real dataset needed."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile


spec = importlib.util.spec_from_file_location("acquire", Path(__file__).with_name("12_acquire_transcg.py"))
acquire = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acquire)


class FakeResponse(io.BytesIO):
    def __init__(self, payload, status, headers):
        super().__init__(payload)
        self.status = status
        self.headers = headers


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rows = [dict(scene=41 if n < 38 else 91, idx=n, cam=cam)
                for n in range(76) for cam in (1, 2)]
        self.manifest = json.dumps(rows).encode()
        (self.root / "manifest.json").write_bytes(self.manifest)
        self.archives = {}
        header = acquire.PNG_SIGNATURE + struct.pack(">I4sIIBBBBBI", 13, b"IHDR", 1280, 720, 8, 2, 0, 0, 0, 0)
        for key, wanted in acquire.required_files(rows).items():
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                for name in wanted:
                    archive.writestr(name, json.dumps({"test": [41, 91]}) if key == "info" else header)
                archive.writestr("transcg/scene41/999/rgb1.png", b"unselected")
                archive.writestr("../../outside.txt", b"unselected")
            self.archives[acquire.drive_url(key)] = buffer.getvalue()
        self.requests = []

    def urlopen(self, request, **kwargs):
        data = self.archives[request.full_url]
        start, end = map(int, request.get_header("Range")[6:].split("-"))
        self.requests.append((start, end))
        return FakeResponse(data[start:end + 1], 206,
                            {"Content-Range": f"bytes {start}-{end}/{len(data)}"})

    def run_mode(self, *args):
        with patch.object(sys, "argv", ["acquire", "--root", str(self.root), *args]), \
                patch.object(acquire.urllib.request, "urlopen", self.urlopen), \
                contextlib.redirect_stdout(io.StringIO()):
            acquire.main()
        self.assertEqual((self.root / "manifest.json").read_bytes(), self.manifest)

    def test_plan_download_verify_resume_and_existing_corruption(self):
        self.run_mode("--plan")
        self.assertEqual(list(self.root.iterdir()), [self.root / "manifest.json"])
        self.run_mode("--download")
        files = list(self.root.rglob("*.png"))
        self.assertEqual(len(files), 608)
        self.assertFalse((self.root / "outside.txt").exists())
        self.assertFalse(list(self.root.rglob("*.zip")))
        timestamps = {p: p.stat().st_mtime_ns for p in files}
        self.run_mode("--verify")
        self.run_mode("--download")
        self.assertEqual(timestamps, {p: p.stat().st_mtime_ns for p in files})
        files[0].write_bytes(b"corrupt existing file")
        with self.assertRaisesRegex(ValueError, "Existing file differs"):
            self.run_mode("--download")
        self.assertEqual(files[0].read_bytes(), b"corrupt existing file")

    def test_budget_blocks_before_writes(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.run_mode("--download", "--max-subset-gb", "0.000001")
        self.assertEqual(list(self.root.iterdir()), [self.root / "manifest.json"])

    def test_mirror_resume_keeps_existing_files_and_checks_official_sizes(self):
        self.run_mode("--download")
        timestamps = {p: p.stat().st_mtime_ns for p in self.root.rglob("*.png")}
        sizes = {}
        selection = {}
        for key in (5, 10, "info"):
            payload = self.archives[acquire.drive_url(key)]
            self.archives[acquire.archive_url(key, "huggingface")] = payload
            sizes[key] = len(payload)
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                chosen = acquire.select_entries(archive, acquire.required_files(json.loads(self.manifest))[key])
                selection[key] = (len(chosen), sum(i.file_size for i in chosen.values()),
                                  sum(i.compress_size for i in chosen.values()))
        with patch.object(acquire, "OFFICIAL_SIZES", sizes), \
                patch.object(acquire, "OFFICIAL_SELECTION", selection):
            self.run_mode("--download", "--source", "huggingface")
            self.assertEqual(timestamps, {p: p.stat().st_mtime_ns for p in self.root.rglob("*.png")})
            sizes[5] += 1
            with self.assertRaisesRegex(ValueError, "differs from"):
                self.run_mode("--download", "--source", "huggingface")

    def test_missing_entry_blocks_before_writes(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("transcg/other", b"not a required file")
        self.archives[acquire.drive_url(10)] = buffer.getvalue()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.run_mode("--download")
        self.assertEqual(list(self.root.iterdir()), [self.root / "manifest.json"])

    def test_no_range_support_is_rejected_without_body_read(self):
        class NeverRead(FakeResponse):
            def read(self, *args):
                raise AssertionError("Must not read a full archive response")
        with patch.object(acquire.urllib.request, "urlopen", side_effect=lambda *a, **k: NeverRead(b"", 200, {})), \
                patch.object(acquire.time, "sleep"):
            with self.assertRaisesRegex(OSError, "Refusing a full download"):
                acquire.RangeReader("https://example.invalid/archive.zip")

    def test_transient_non_range_response_retries_without_reading_body(self):
        calls = 0

        def respond(request, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return FakeResponse(b"not consumed", 200, {})
            return self.urlopen(request, **kwargs)

        with patch.object(acquire.urllib.request, "urlopen", respond), \
                patch.object(acquire.time, "sleep"):
            with acquire.RangeReader(acquire.drive_url(5)) as reader:
                self.assertTrue(reader.read(4).startswith(b"PK"))
        self.assertEqual(calls, 2)

    def test_truncated_range_rejected(self):
        with patch.object(acquire.urllib.request, "urlopen", side_effect=lambda *a, **k:
                          FakeResponse(b"short", 206, {"Content-Range": "bytes 0-31/100"})), \
                patch.object(acquire.time, "sleep"):
            with self.assertRaisesRegex(OSError, "4 attempts"):
                acquire.RangeReader("https://example.invalid/archive.zip")

    def test_bad_zip_crc_removes_temporary_file(self):
        # Stored payload damage retains a valid directory but fails member CRC.
        buffer = io.BytesIO()
        wanted = acquire.required_files(json.loads(self.manifest))[5]
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
            for name in wanted:
                archive.writestr(name, acquire.PNG_SIGNATURE + b"damaged payload marker" * 2)
        data = buffer.getvalue().replace(b"damaged payload marker", b"changed payload marker", 1)
        self.archives[acquire.drive_url(5)] = data
        with self.assertRaises(zipfile.BadZipFile):
            self.run_mode("--download")
        self.assertFalse(list(self.root.rglob("*.download.png")))
        self.assertFalse(list(self.root.rglob("rgb*.png")))


if __name__ == "__main__":
    unittest.main()
