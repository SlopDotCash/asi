"""intentional_td_development must refuse duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so ``--output a --output b``
silently claimed ``b`` and dropped ``a``; a duplicated ``--plan`` was
accepted and ``--pla`` abbreviated ``--plan``.
"""
import contextlib
import io
import sys
import unittest
from unittest import mock

from alberta_framework.benchmarks import intentional_td_development as dev


class DuplicateOptionsTests(unittest.TestCase):
    def run_main(self, argv):
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["intentional_td_development"] + argv):
            with contextlib.redirect_stderr(stderr), \
                    contextlib.redirect_stdout(io.StringIO()):
                try:
                    code = dev.main()
                except SystemExit as error:
                    code = error.code
        return code, stderr.getvalue()

    def test_duplicate_option_and_flag_are_refused(self):
        for argv in (
            ["--output", "a.json", "--output", "b.json"],
            ["--plan", "--plan"],
        ):
            code, err = self.run_main(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.run_main(["--pla"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)

    def test_single_spelling_still_parses(self):
        with mock.patch.object(dev, "development_plan", return_value={"ok": True}):
            code, _ = self.run_main(["--plan"])
        self.assertIsNone(code)


if __name__ == "__main__":
    unittest.main()
