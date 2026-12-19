"""Argument handling for the native/plasticity qualification driver.

The worker dispatch indexed sys.argv directly and treated every kind other
than "native" as the diagnostic lane, so a typo such as "natve" silently ran
(and exclusively published) the wrong lane, extra arguments were ignored,
a missing argument crashed with IndexError, and --help crashed instead of
printing usage. The label was also interpolated into the published filename
unchecked.
"""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    ROOT
    / "outputs/native_and_plasticity_qualification/2026-10-09/run.py"
)


class NativePlasticityRunArguments(unittest.TestCase):
    def test_invalid_worker_arguments_refused(self):
        for args in [
            ("--bogus",),
            ("natve", "15780", "run"),
            ("native", "15780"),
            ("native", "15780", "run", "extra"),
            ("native", "not-an-int", "run"),
            ("native", "-1", "run"),
            ("native", "15780", "../escape"),
            ("diagnostic", "15830", "bogus-label"),
        ]:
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

    def test_worker_refuses_unknown_kind_directly(self):
        spec = importlib.util.spec_from_file_location(
            "native_plasticity_run", SCRIPT
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with self.assertRaises(ValueError):
            module.worker("natve", 15780, "run")
        self.assertEqual(
            module.parse_worker_args(["native", "15780", "replay"]),
            ("native", 15780, "replay"),
        )
        self.assertEqual(
            module.parse_worker_args(["diagnostic", "15830", "run"]),
            ("diagnostic", 15830, "run"),
        )


if __name__ == "__main__":
    unittest.main()
