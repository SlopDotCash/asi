"""make_sota_videos takes no arguments; unknown/abbreviated ones must be refused
before any rendering or media directory creation."""
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/ipmnist_screening/media/make_sota_videos.py"


@unittest.skipUnless(
    importlib.util.find_spec("matplotlib") is not None
    and importlib.util.find_spec("numpy") is not None,
    "requires matplotlib and numpy",
)
class MakeSotaVideosArguments(unittest.TestCase):
    def test_unknown_arguments_refused(self):
        for args in [("--bogus",), ("extra",), ("--h",), ("--he",), ("--hel",)]:
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), *args],
                    capture_output=True, text=True, timeout=120, cwd=ROOT,
                )
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn("usage:", result.stderr)


if __name__ == "__main__":
    unittest.main()
