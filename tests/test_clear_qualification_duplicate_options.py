"""clear_qualification CLI must refuse duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so a repeated option silently
re-aimed the run at the second value and dropped the first, a repeated
flag was silently accepted, and an abbreviated long option was
accepted as the full spelling.
"""
import contextlib
import io
import unittest

from alberta_framework.benchmarks import clear_qualification


class DuplicateOptionsTests(unittest.TestCase):
    def run_main(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(
            io.StringIO()
        ):
            try:
                code = clear_qualification.main(argv)
            except SystemExit as error:
                code = error.code
        return code, stderr.getvalue()

    def test_duplicate_options_are_refused(self):
        for argv in [['--dataset-root', 'a', '--dataset-root', 'b'], ['--prospective-assets', '--prospective-assets']]:
            code, err = self.run_main(list(argv))
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.run_main(['--dataset', 'a'])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)


if __name__ == "__main__":
    unittest.main()
