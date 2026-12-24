"""rule_discovery_summary must refuse duplicate/abbreviated scalar options.

Plain argparse ``store`` is last-wins, so a repeated ``--screen-dir``,
``--confirm-dir`` or ``--seeds`` silently re-aimed the summary at the
second value; ``--screen`` abbreviated ``--screen-dir``.
"""
import contextlib
import io
import unittest
from pathlib import Path

from alberta_framework.benchmarks.rule_discovery_summary import _parser

_BASE = ["--screen-dir", "s", "--confirm-dir", "c"]


class DuplicateOptionsTests(unittest.TestCase):
    def parse(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                return _parser().parse_args(argv), stderr.getvalue()
            except SystemExit as error:
                return error.code, stderr.getvalue()

    def test_duplicate_options_are_refused(self):
        for argv in (
            _BASE + ["--screen-dir", "t"],
            _BASE + ["--confirm-dir", "d"],
            _BASE + ["--seeds", "0", "--seeds", "1"],
        ):
            code, err = self.parse(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.parse(["--screen", "s", "--confirm-dir", "c"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)

    def test_single_spelling_still_parses(self):
        args, _ = self.parse(_BASE + ["--seeds", "3", "4"])
        self.assertEqual(args.screen_dir, Path("s"))
        self.assertEqual(args.confirm_dir, Path("c"))
        self.assertEqual(args.seeds, [3, 4])


if __name__ == "__main__":
    unittest.main()
