"""Argument handling for the bounded-elastic matched-development audit.

main() never inspected sys.argv, so --help or any stray argument went
straight to the audit: on the retained tree that is a FileExistsError
traceback for audit.v1.json instead of usage, and on a tree without the
audit file it would exclusively create that one-shot audit instead of
failing as a usage error.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/bounded_elastic_matched_development/audit.py"


class BoundedElasticAuditArguments(unittest.TestCase):
    def test_unknown_arguments_refused_before_audit(self):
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
