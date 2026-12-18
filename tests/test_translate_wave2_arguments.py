"""Argument handling for the wave-2 genome translator.

main() read only sys.argv[1] (defaulting to search_gauss_v2.json), so an
extra argument was silently ignored and --help was treated as a path.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/rule_discovery/translate_wave2.py"


class TranslateWave2Arguments(unittest.TestCase):
    def test_extra_or_unknown_arguments_refused(self):
        for args in [("a.json", "extra"), ("--bogus",), ("--hel",)]:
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
