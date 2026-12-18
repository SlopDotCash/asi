"""Argument handling for the rule-discovery real-screen summary writer.

main() took no arguments and ignored argv entirely, then rewrote
real_screen_v1.json via _atomic_write_json. A typo'd invocation therefore
still rewrote the retained summary instead of refusing.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/rule_discovery/write_real_screen_summary.py"


class WriteRealScreenSummaryArguments(unittest.TestCase):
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
