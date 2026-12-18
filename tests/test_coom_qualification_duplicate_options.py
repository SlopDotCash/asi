"""COOM qualification must refuse duplicate/abbreviated options and flags.

Plain argparse ``store`` is last-wins, so ``--sequence CD8 --sequence CO8``
and ``--steps-per-task 1 --steps-per-task 9`` silently ran the second
value, a duplicated ``--catalog-only`` was accepted, and ``--seq``
abbreviated ``--sequence``.
"""
import contextlib
import io
import unittest

from alberta_framework.benchmarks import coom_qualification as coom


class DuplicateOptionsTests(unittest.TestCase):
    def run_main(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                code = coom.main(argv)
            except SystemExit as error:
                code = error.code
        return code, stderr.getvalue()

    def test_duplicate_options_and_flag_are_refused(self):
        for argv in (
            ["--sequence", "CD8", "--sequence", "CO8"],
            ["--steps-per-task", "1", "--steps-per-task", "9"],
            ["--catalog-only", "--catalog-only"],
        ):
            code, err = self.run_main(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.run_main(["--seq", "CD8"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)

    def test_single_catalog_flag_still_works(self):
        code, _ = self.run_main(["--catalog-only"])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
