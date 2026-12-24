"""Argument handling for the FOV paired-comparison builder.

main() took no arguments and ignored argv entirely, then rewrote
fov_paired_comparison_dqn_seeds0_29.json. A typo'd invocation therefore
still rewrote the retained artifact instead of refusing.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/forager/build_fov_paired_comparison.py"
OUTPUT = ROOT / "outputs/forager/fov_paired_comparison_dqn_seeds0_29.json"


class BuildFovPairedComparisonArguments(unittest.TestCase):
    def test_unknown_arguments_refused(self):
        before = OUTPUT.read_bytes() if OUTPUT.exists() else None
        for args in [("--bogus",), ("extra",), ("--hel",)]:
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), *args],
                    capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(result.returncode, 2, f"args={args}")
                self.assertEqual(result.stdout, "", f"args={args}")
                self.assertIn("usage:", result.stderr, f"args={args}")
        after = OUTPUT.read_bytes() if OUTPUT.exists() else None
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
