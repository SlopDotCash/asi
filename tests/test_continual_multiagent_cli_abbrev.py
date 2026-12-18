"""Abbreviated long options in the continual multi-agent CLI.

argparse prefix matching silently accepted --out as --output, --ver as
--verify and --seed-sta as --seed-start, so a truncated flag could start
a generation or verification the operator did not spell.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ContinualMultiagentCliAbbrev(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "alberta_framework.evaluation.continual_multiagent_cli",
                *args,
            ],
            capture_output=True, text=True, timeout=60, cwd=ROOT,
        )

    def test_abbreviated_long_options_refused(self) -> None:
        for args in [
            ("--out", "x.json"),
            ("--ver", "x.json"),
            ("--seed-sta", "1"),
            ("--hel",),
        ]:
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
