"""JEPA transfer feasibility must refuse duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so a repeated ``--steps`` (or any
other scalar) silently ran the second value and dropped the first;
``--step`` also abbreviated ``--steps``.
"""
import contextlib
import io
import unittest
from unittest import mock

from alberta_framework.benchmarks import jepa_transfer_feasibility as jepa


class DuplicateOptionsTests(unittest.TestCase):
    def run_main(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                code = jepa.main(argv)
            except SystemExit as error:
                code = error.code
        return code, stderr.getvalue()

    def test_duplicate_options_are_refused(self):
        for argv in (
            ["--steps", "1", "--steps", "2"],
            ["--phase-length", "1", "--phase-length", "2"],
            ["--exploration-period", "1", "--exploration-period", "2"],
        ):
            code, err = self.run_main(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.run_main(["--step", "1"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)

    def test_single_spelling_still_parses_cleanly(self):
        payload = mock.Mock()
        payload.to_payload.return_value = {}
        with mock.patch.object(
                jepa, "run_jepa_transfer_feasibility", return_value=payload) as run, \
                mock.patch.object(jepa, "validate_jepa_transfer_payload"):
            code, _ = self.run_main(["--steps", "8"])
        self.assertEqual(code, 0)
        self.assertEqual(run.call_args.args[0].steps, 8)


if __name__ == "__main__":
    unittest.main()
