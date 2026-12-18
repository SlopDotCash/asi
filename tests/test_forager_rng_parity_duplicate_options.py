"""forager_rng_parity must refuse duplicate/abbreviated scalar options.

Plain argparse ``store`` is last-wins, so ``--seed 1 --seed 2`` silently
ran the parity probe under the second seed and dropped the first, and
``--see`` abbreviated ``--seed``.
"""
import contextlib
import io
import unittest

from alberta_framework.benchmarks.forager_rng_parity import build_argument_parser

_BASE = ["--seed", "1", "--actions", "0,1,2"]


class DuplicateOptionsTests(unittest.TestCase):
    def parse(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                return build_argument_parser().parse_args(argv), stderr.getvalue()
            except SystemExit as error:
                return error.code, stderr.getvalue()

    def test_duplicate_options_are_refused(self):
        for argv in (
            _BASE + ["--seed", "2"],
            _BASE + ["--actions", "3,3"],
            _BASE + ["--collector", "wrapper", "--collector", "direct"],
        ):
            code, err = self.parse(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.parse(["--see", "1", "--actions", "0,1"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)

    def test_single_spelling_still_parses(self):
        args, _ = self.parse(_BASE + ["--collector", "wrapper"])
        self.assertEqual(args.seed, 1)
        self.assertEqual(args.actions, (0, 1, 2))
        self.assertEqual(args.collector, "wrapper")


if __name__ == "__main__":
    unittest.main()
