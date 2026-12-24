"""Argument handling for the frozen AdamO matched-screen analysis.

main() took no arguments and ignored argv entirely, then overwrote
analysis_summary.json, so a typo'd invocation still rewrote the
retained artifact instead of refusing.
"""

import hashlib
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/adamo_matched_screen_v1/analyze_adamo.py"
SUMMARY = SCRIPT.parent / "analysis_summary.json"


def summary_digest():
    if not SUMMARY.exists():
        return None
    return hashlib.sha256(SUMMARY.read_bytes()).hexdigest()


class AnalyzeAdamoArguments(unittest.TestCase):
    def test_unknown_arguments_refused_without_rewriting_summary(self):
        before = summary_digest()
        for args in [("--bogus",), ("extra",), ("--hel",)]:
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), *args],
                    capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(result.returncode, 2, f"args={args}")
                self.assertEqual(result.stdout, "", f"args={args}")
                self.assertIn("usage:", result.stderr, f"args={args}")
        self.assertEqual(summary_digest(), before)


if __name__ == "__main__":
    unittest.main()
