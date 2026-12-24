"""Evidence manifest CLI must refuse duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so ``--root x --root y`` silently
validated ``y`` and a repeated ``--output`` re-aimed the manifest at the
second path; ``--out`` abbreviated ``--output``.
"""
import contextlib
import io
import unittest
from pathlib import Path

from alberta_framework.evaluation import evidence_manifest_cli as cli


class DuplicateOptionsTests(unittest.TestCase):
    def parse(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            try:
                return cli._parser().parse_args(argv), stderr.getvalue()
            except SystemExit as error:
                return error.code, stderr.getvalue()

    def test_duplicate_options_are_refused(self):
        for argv in (
            ["--root", "x", "--root", "y"],
            ["--output", "a.json", "--output", "b.json"],
        ):
            code, err = self.parse(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.parse(["--out", "a.json"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)

    def test_single_options_still_parse(self):
        args, _ = self.parse(["--root", "x", "--output", "a.json"])
        self.assertEqual(args.root, Path("x"))
        self.assertEqual(args.output, Path("a.json"))


if __name__ == "__main__":
    unittest.main()
