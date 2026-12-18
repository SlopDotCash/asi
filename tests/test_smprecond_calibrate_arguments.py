"""Argument handling for the smprecond_r1 calibration script.

The script defined no arguments and never read sys.argv, yet running it
loads MNIST, runs every calibration arm, and writes calibration JSON.
A mistyped flag was silently dropped and the run proceeded anyway.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/ipmnist_screening/smprecond_r1/calibrate.py"


class SmprecondCalibrateArguments(unittest.TestCase):
    def test_unknown_arguments_refused(self):
        for args in [("--bogus",), ("extra",), ("--hel",)]:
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
