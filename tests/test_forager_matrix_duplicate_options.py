"""Forager matrix CLI must refuse duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so a repeated ``--output-dir``
silently re-aimed the matrix artifacts at the second directory, a
repeated ``--dry-run`` was silently accepted, and ``--out`` abbreviated
``--output-dir``."""
import contextlib
import io
import unittest

from alberta_framework.benchmarks import forager_matrix


class DuplicateOptionsTests(unittest.TestCase):
    def run_main(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(
            io.StringIO()
        ):
            try:
                code = forager_matrix.main(argv)
            except SystemExit as error:
                code = error.code
        return code, stderr.getvalue()

    def test_duplicate_options_are_refused(self):
        for argv in [['manifest.json', '--output-dir', 'a', '--output-dir', 'b'], ['manifest.json', '--output-dir', 'a', '--dry-run', '--dry-run']]:
            code, err = self.run_main(list(argv))
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.run_main(['manifest.json', '--out', 'a'])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)


if __name__ == "__main__":
    unittest.main()
