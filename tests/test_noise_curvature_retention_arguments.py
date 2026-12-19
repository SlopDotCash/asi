"""Argument handling for the noise-curvature retention validator.

validate_retention.py ignored sys.argv entirely, so --help or a stray
argument ran the full retained-grid validation and printed PASS as if
invoked correctly, instead of printing usage or failing as a usage error.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    ROOT
    / "outputs/noise_curvature_ipmnist_retention/grid1-2026-10-05/validate_retention.py"
)


class NoiseRetentionArguments(unittest.TestCase):
    def test_unknown_arguments_refused(self):
        for args in [("--bogus",), ("--hel",), ("extra",)]:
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
