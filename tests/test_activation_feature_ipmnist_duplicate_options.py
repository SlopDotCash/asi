"""Activation-feature IPMNIST must refuse duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so a repeated ``--arm``, ``--seed``
or ``--output`` silently re-aimed the shard at the second value and
dropped the first; ``--out`` also abbreviated ``--output``.
"""
import contextlib
import io
import unittest
from pathlib import Path

from alberta_framework.benchmarks import activation_feature_ipmnist as lane

_ARM = next(iter(lane.ACTIVATION_FEATURE_SPECS))
_SEED = str(lane.DEVELOPMENT_SEEDS[0])
_BASE = ["--arm", _ARM, "--seed", _SEED, "--output", "out.json"]


class DuplicateOptionsTests(unittest.TestCase):
    def parse(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            try:
                return lane._parser().parse_args(argv), stderr.getvalue()
            except SystemExit as error:
                return error.code, stderr.getvalue()

    def test_duplicate_options_are_refused(self):
        for argv in (
            _BASE + ["--output", "other.json"],
            _BASE + ["--tasks", "1", "--tasks", "2"],
            _BASE + ["--seed", _SEED],
        ):
            code, err = self.parse(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.parse(
            ["--arm", _ARM, "--seed", _SEED, "--out", "out.json"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)

    def test_single_spelling_still_parses(self):
        args, _ = self.parse(_BASE)
        self.assertEqual(args.output, Path("out.json"))
        self.assertEqual(args.arm, _ARM)


if __name__ == "__main__":
    unittest.main()
