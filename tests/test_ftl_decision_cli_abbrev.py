"""Abbreviated long options in the FTL decision CLI.

argparse prefix matching silently accepted --out as --output and --ver
as --verify, so a truncated flag could start a generation or a
verification the operator did not spell.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class FtlDecisionCliAbbrev(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "alberta_framework.evaluation.ftl_decision_cli",
                *args,
            ],
            capture_output=True, text=True, timeout=60, cwd=ROOT,
        )

    def test_abbreviated_long_options_refused(self) -> None:
        for args in [("--out", "x.json"), ("--ver", "x.json"), ("--hel",)]:
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("unrecognized arguments", result.stderr)

    def test_exact_help_still_works(self) -> None:
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--output", result.stdout)


if __name__ == "__main__":
    unittest.main()
