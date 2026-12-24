"""BiMU matched campaign CLI must refuse duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so ``plan --root x --root y``
silently planned into ``y`` and dropped ``x``, and a repeated
``--arm``/``--seed`` on ``run-shard`` re-aimed the shard at the second
value; ``--ro`` abbreviated ``--root``.
"""
import contextlib
import io
import unittest
from pathlib import Path

from alberta_framework.evaluation import bimu_matched_campaign as cli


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
            ["plan", "--root", "x", "--root", "y"],
            ["validate", "--root", "x", "--data-home", "a", "--data-home", "b"],
            [
                "run-shard", "--root", "x",
                "--arm", cli._ARMS[0], "--arm", cli._ARMS[0],
                "--seed", str(cli.FROZEN_BIMU_MATCHED_PLAN.seeds[0]),
            ],
        ):
            code, err = self.parse(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.parse(["plan", "--ro", "x"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)

    def test_single_options_still_parse(self):
        args, _ = self.parse(["plan", "--root", "x"])
        self.assertEqual(args.root, Path("x"))


if __name__ == "__main__":
    unittest.main()
