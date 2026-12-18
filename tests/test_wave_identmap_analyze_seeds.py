"""Regression: wave identmap analyze refuses bad seed arguments.

``int()`` accepted ``+0``/``00``/``0_1`` spellings, a repeated seed
silently double-counted in the paired mean/CI, and a seed count the
t-table does not cover crashed on ``tc[n-1]`` after printing rows.
"""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ("outputs/ipmnist_screening/"
                 "wave_identmap50_r_idet003_s005625_anneal_polyak/analyze.py")

class WaveIdentmapAnalyzeSeeds(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args],
                              capture_output=True, text=True, timeout=60, cwd=ROOT)
    def test_duplicate_seeds_refused(self):
        result = self.run_script("0", "0", "1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicate seeds", result.stderr)
    def test_non_plain_spellings_refused(self):
        for args in (("+0", "1", "2"), ("00", "1", "2"), ("0_1", "2", "3")):
            with self.subTest(args=args):
                result = self.run_script(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("plain decimal", result.stderr)
    def test_unsupported_count_refused(self):
        result = self.run_script("0", "1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("3, 10, or 20 seeds", result.stderr)

if __name__ == "__main__":
    unittest.main()
