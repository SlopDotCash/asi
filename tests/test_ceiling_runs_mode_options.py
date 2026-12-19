"""Mode options for the ceiling measurement runner.

ceiling_runs.py silently dropped options the chosen mode does not read:
--n-tasks outside carried mode, --spec in batch mode, and a carried
--n-tasks 0 quietly became the 60-task default (``args.n_tasks or 60``),
so a mistyped invocation ran (and wrote) a different measurement than
the one named on the command line.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/ipmnist_screening/ceiling/ceiling_runs.py"


class CeilingRunsModeOptions(unittest.TestCase):
    def test_mode_irrelevant_options_refused(self):
        cases = [
            ("stationary", "--seed", "1", "--n-tasks", "5"),
            ("full", "--seed", "1", "--n-tasks", "5"),
            ("batch", "--seed", "1", "--spec", "sigma0_ndecay099"),
            ("carried", "--seed", "1", "--n-tasks", "0"),
        ]
        for args in cases:
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), *args],
                    capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(result.returncode, 2, f"args={args}")
                self.assertEqual(result.stdout, "", f"args={args}")
                self.assertIn("usage:", result.stderr, f"args={args}")


if __name__ == "__main__":
    unittest.main()
