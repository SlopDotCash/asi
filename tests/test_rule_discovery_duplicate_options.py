"""Rule discovery CLI must refuse duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so ``search --out a --out b``
silently wrote the search result to ``b`` and dropped ``a``, and a
repeated ``--population``/``--eval-seeds`` re-aimed the search at the
second value; ``--ou`` abbreviated ``--out``.
"""
import contextlib
import io
import unittest

from alberta_framework.benchmarks import rule_discovery


class DuplicateOptionsTests(unittest.TestCase):
    def run_main(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(
            io.StringIO()
        ):
            try:
                code = rule_discovery.main(argv)
            except SystemExit as error:
                code = error.code
        return code, stderr.getvalue()

    def test_duplicate_options_are_refused(self):
        for argv in (
            ["search", "--out", "a.json", "--out", "b.json"],
            ["search", "--out", "a.json", "--population", "8", "--population", "16"],
            ["search", "--out", "a.json", "--eval-seeds", "0", "--eval-seeds", "1"],
        ):
            code, err = self.run_main(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.run_main(["search", "--ou", "a.json"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)


if __name__ == "__main__":
    unittest.main()
