"""Reference-life scorecard CLI must refuse duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so ``plan --output a --output b``
silently wrote the plan to ``b`` and dropped ``a``; ``--out`` abbreviated
``--output``."""
import contextlib
import io
import unittest

from alberta_framework.benchmarks import reference_life_scorecard


class DuplicateOptionsTests(unittest.TestCase):
    def run_main(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(
            io.StringIO()
        ):
            try:
                code = reference_life_scorecard.main(argv)
            except SystemExit as error:
                code = error.code
        return code, stderr.getvalue()

    def test_duplicate_options_are_refused(self):
        for argv in [['plan', '--output', 'a.json', '--output', 'b.json'], ['summarize', '--output', 'a.json', '--output', 'b.json', 's.json']]:
            code, err = self.run_main(list(argv))
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.run_main(['plan', '--out', 'a.json'])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)


if __name__ == "__main__":
    unittest.main()
