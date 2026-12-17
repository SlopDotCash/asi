"""Argument handling for the IPMNIST frontier ranking diagnostic.

main() used to test ``"--winners-only" in sys.argv`` / ``"--json" in
sys.argv``, so a typo such as ``--winner-only`` (or any unknown flag)
was silently ignored and the default table printed with exit 0.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/ipmnist_screening/frontier_rank.py"


class FrontierRankArguments(unittest.TestCase):
    def assert_refused(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 2, f"args={args}")
        self.assertEqual(result.stdout, "", f"args={args}")
        self.assertIn("usage:", result.stderr, f"args={args}")

    def test_unknown_and_typo_arguments_refused(self):
        for args in [("--winner-only",), ("--bogus",), ("extra",),
                     ("--winners",), ("--json", "--bogus")]:
            with self.subTest(args=args):
                self.assert_refused(*args)


if __name__ == "__main__":
    unittest.main()
