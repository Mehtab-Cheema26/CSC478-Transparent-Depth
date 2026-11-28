"""Exercise the overnight shell orchestration with fake Python commands only."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
GIT_BASH = Path("C:/Program Files/Git/bin/bash.exe")
BASH = str(GIT_BASH) if os.name == "nt" and GIT_BASH.exists() else shutil.which("bash")


@unittest.skipUnless(BASH, "Bash is required for shell orchestration tests")
class OvernightTests(unittest.TestCase):
    def run_job(self, failure=""):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        activation = root / "venv/bin/activate"
        activation.parent.mkdir(parents=True)
        activation.write_text('''python() {
  printf '%s\\n' "$*" >> "$FAKE_CALLS"
  if [[ -n "$FAKE_FAILURE" && "$*" == *"$FAKE_FAILURE"* ]]; then
    printf 'simulated failure\\n'
    return 23
  fi
  printf 'simulated success\\n'
}
export -f python
''', encoding="utf-8")
        environment = dict(os.environ, EXPANSION_VENV=(root / "venv").as_posix(),
                           EXPANSION_RUN_DIR=(root / "runs").as_posix(),
                           FAKE_CALLS=(root / "calls.txt").as_posix(), FAKE_FAILURE=failure)
        result = subprocess.run([BASH, "code/run_expansion_overnight.sh"], cwd=ROOT,
                                env=environment, capture_output=True, text=True, timeout=30)
        status = (root / "runs/overnight_status.txt").read_text()
        calls = (root / "calls.txt").read_text().splitlines()
        logs = list((root / "runs").glob("*.log"))
        self.assertEqual(len(logs), 1)
        return result, status, calls, logs[0].read_text()

    def test_complete_pipeline_records_success_and_only_mask_commands(self):
        result, status, calls, log = self.run_job()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(status.startswith("COMPLETE:"))
        self.assertEqual(len(calls), 7)
        self.assertIn("--limit 2", calls[4])
        self.assertIn("14_summarize_expansion.py", calls[-1])
        self.assertTrue(all("05_run_all_da3" not in command for command in calls))
        self.assertIn("full frozen mask batch", log)

    def test_download_failure_stops_before_inference_and_records_stage(self):
        result, status, calls, log = self.run_job("--download")
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertTrue(status.startswith("FAILED: stage=download isolated dataset exit=23"))
        self.assertEqual(len(calls), 2)
        self.assertNotIn("11_predict_masks.py", "\n".join(calls))
        self.assertIn("simulated failure", log)


if __name__ == "__main__":
    unittest.main()
