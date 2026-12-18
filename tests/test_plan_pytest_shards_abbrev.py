"""Abbreviated long options in the CI shard planner.

argparse prefix matching silently accepted --node as --nodeids (and
--hel as --help), so a truncated CI flag was not refused.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github/scripts/plan_pytest_shards.py"


class PlanPytestShardsAbbrev(unittest.TestCase):
    def run_script(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True, text=True, timeout=60, cwd=ROOT,
        )

    def test_abbreviated_long_options_refused(self) -> None:
        for args in [("--node", "ids.txt"), ("--shar", "2"), ("--hel",)]:
            with self.subTest(args=args):
                result = self.run_script(*args)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("unrecognized arguments", result.stderr)

    def test_exact_help_still_works(self) -> None:
        result = self.run_script("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--nodeids", result.stdout)


if __name__ == "__main__":
    unittest.main()
