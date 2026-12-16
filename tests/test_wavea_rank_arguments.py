"""waveA_rank takes no arguments; unknown/abbreviated ones must be refused."""
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/ipmnist_screening/waveA_rank.py"


@unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "requires numpy")
class WaveARankArguments(unittest.TestCase):
    def test_unknown_arguments_refused(self):
        for args in [("--bogus",), ("extra",), ("--h",), ("--he",), ("--hel",)]:
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), *args],
                    capture_output=True, text=True, timeout=60, cwd=ROOT,
                )
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn("usage:", result.stderr)


if __name__ == "__main__":
    unittest.main()
