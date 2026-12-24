"""L2-ER development CLI must refuse duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so ``--data-home a --data-home b``
silently ran against ``b`` and dropped ``a``; ``--data`` abbreviated
``--data-home``."""
import contextlib
import io
import unittest

from alberta_framework.benchmarks import l2er_matched_development


class DuplicateOptionsTests(unittest.TestCase):
    def run_main(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(
            io.StringIO()
        ):
            try:
                code = l2er_matched_development.main(argv)
            except SystemExit as error:
                code = error.code
        return code, stderr.getvalue()

    def test_duplicate_options_are_refused(self):
        for argv in [['--data-home', 'a', '--data-home', 'b']]:
            code, err = self.run_main(list(argv))
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.run_main(['--data', 'a'])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)


if __name__ == "__main__":
    unittest.main()
