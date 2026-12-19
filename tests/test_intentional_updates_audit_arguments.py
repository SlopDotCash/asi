"""Argument handling for the Intentional Updates audit script.

main() took sys.argv[1] as the output path unchecked: --help (or any
option-like typo) ran the full 25-shard audit and then exclusive-created
a file literally named after the flag, instead of printing usage.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/ipmnist_screening/intentional_updates_r1/audit.py"


class IntentionalUpdatesAuditArguments(unittest.TestCase):
    def test_option_like_and_extra_arguments_refused(self):
        for args in [("--bogus",), ("--hel",), ("out.json", "extra")]:
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), *args],
                    capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(result.returncode, 2, f"args={args}")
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
