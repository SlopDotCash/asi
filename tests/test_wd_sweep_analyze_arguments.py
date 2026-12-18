"""Argument handling for the wd_sweep_screen decision script.

The mode came straight from sys.argv[1] with no validation: an unknown
mode fell through every branch and exited 0 having done nothing, a
missing mode crashed with IndexError, and extra arguments were ignored
even for modes that write decision files.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/ipmnist_screening/wd_sweep_screen/analyze.py"


class WdSweepAnalyzeArguments(unittest.TestCase):
    def test_unknown_or_extra_arguments_refused(self):
        for args in [("bogus",), (), ("tune", "extra"), ("--bogus",), ("--hel",)]:
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), *args],
                    capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(result.returncode, 2, f"args={args}")
                self.assertEqual(result.stdout, "", f"args={args}")
                self.assertIn("usage:", result.stderr, f"args={args}")

    def test_help_exits_zero(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--help"],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
