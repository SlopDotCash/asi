"""The open-screen scorer must refuse duplicate/abbreviated scalar options.

Plain argparse ``store`` is last-wins, so a repeated ``--payload-root``,
``--result-root`` or ``--horizon`` silently re-aimed scoring at the second
value; ``--payl`` also abbreviated ``--payload-root``. ``--seed`` is
append and stays repeatable.
"""
import contextlib
import io
import sys
import unittest
from unittest import mock

from alberta_framework.benchmarks import _foragax_open_screen_scorer as scorer

_BASE = ["--payload-root", "p", "--result-root", "r", "--horizon", "4", "--seed", "1"]


class DuplicateOptionsTests(unittest.TestCase):
    def run_main(self, argv):
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["scorer"] + argv):
            with contextlib.redirect_stderr(stderr), \
                    contextlib.redirect_stdout(io.StringIO()):
                try:
                    code = scorer.main()
                except SystemExit as error:
                    code = error.code
        return code, stderr.getvalue()

    def test_duplicate_options_are_refused(self):
        for argv in (
            _BASE + ["--payload-root", "q"],
            _BASE + ["--result-root", "s"],
            _BASE + ["--horizon", "8"],
        ):
            code, err = self.run_main(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.run_main(
            ["--payl", "p", "--result-root", "r", "--horizon", "4", "--seed", "1"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)

    def test_single_spelling_and_append_seed_still_parse(self):
        with mock.patch.object(scorer, "score_archives", return_value={}) as score:
            code, _ = self.run_main(_BASE + ["--seed", "2"])
        self.assertIsNone(code)
        self.assertEqual(score.call_args.args[2], [1, 2])


if __name__ == "__main__":
    unittest.main()
