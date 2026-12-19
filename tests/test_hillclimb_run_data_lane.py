"""Lane/option handling for the hillclimb-local re-run driver.

run.py accepted --data on the switching/riverswim reference lanes and
silently ignored it (the MNIST directory is only read by the IPMNIST
lanes), so a mistyped lane still dispatched a reference run. It also
created the --out directory before validating that IPMNIST lanes had
--data at all.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/hillclimb_local/2026-11-07/run.py"


class HillclimbRunDataLane(unittest.TestCase):
    def run_driver(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True, text=True, timeout=120,
        )

    def test_data_refused_on_reference_lanes(self):
        for lane in ("switching", "riverswim"):
            with self.subTest(lane=lane), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "out"
                result = self.run_driver(
                    lane, "prototype", "1",
                    "--out", str(out), "--data", str(Path(tmp) / "mnist"),
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("--data is only valid for IPMNIST lanes", result.stderr)
                self.assertFalse(out.exists())

    def test_missing_data_refused_before_creating_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            result = self.run_driver("ipmnist", "arm", "1", "--out", str(out))
            self.assertEqual(result.returncode, 2)
            self.assertIn("--data is required for IPMNIST", result.stderr)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
