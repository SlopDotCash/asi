"""Argument handling for the native/plasticity qualification scripts.

audit.py and verify.py ignored sys.argv entirely: --help or any stray
argument ran the full validation (and audit.py went on to its
exclusive-create summary.json write) instead of printing usage or
failing as a usage error first.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    ROOT / "outputs/native_and_plasticity_qualification/2026-10-09/audit.py",
    ROOT / "outputs/native_and_plasticity_qualification/2026-10-09/verify.py",
)


class NativePlasticityArguments(unittest.TestCase):
    def test_unknown_arguments_refused(self):
        for script in SCRIPTS:
            for args in [("--bogus",), ("--hel",), ("extra",)]:
                with self.subTest(script=script.name, args=args):
                    result = subprocess.run(
                        [sys.executable, str(script), *args],
                        capture_output=True, text=True, timeout=120,
                    )
                    self.assertEqual(result.returncode, 2, f"args={args}")
                    self.assertEqual(result.stdout, "", f"args={args}")
                    self.assertIn("usage:", result.stderr, f"args={args}")

    def test_help_exits_zero(self):
        for script in SCRIPTS:
            with self.subTest(script=script.name):
                result = subprocess.run(
                    [sys.executable, str(script), "--help"],
                    capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(result.returncode, 0)
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
