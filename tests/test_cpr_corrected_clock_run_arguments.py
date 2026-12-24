"""Argument handling for the corrected-clock CPR panel drivers.

Both run.py copies ignored sys.argv entirely: --help or any stray argument
went straight to reserving the roster (reservation.json, exclusive create)
and dispatching the 25 learner runs, instead of printing usage or failing
as a usage error before anything was reserved.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = (
    ROOT / "outputs/cpr_corrected_clock/2026-10-09/run.py",
    ROOT / "outputs/cpr_corrected_clock/2026-10-09-stable/run.py",
)


class CprRunArguments(unittest.TestCase):
    def test_unknown_arguments_refused_before_reservation(self):
        for script in SCRIPTS:
            for args in [("--bogus",), ("--hel",), ("extra",)]:
                with self.subTest(script=script.parent.name, args=args):
                    result = subprocess.run(
                        [sys.executable, str(script), *args],
                        capture_output=True, text=True, timeout=120,
                    )
                    self.assertEqual(result.returncode, 2, f"args={args}")
                    self.assertEqual(result.stdout, "", f"args={args}")
                    self.assertIn("usage:", result.stderr, f"args={args}")

    def test_help_exits_zero(self):
        for script in SCRIPTS:
            with self.subTest(script=script.parent.name):
                result = subprocess.run(
                    [sys.executable, str(script), "--help"],
                    capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(result.returncode, 0)
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
