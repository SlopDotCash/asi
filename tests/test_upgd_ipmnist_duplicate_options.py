"""UPGD IPMNIST CLI must refuse duplicate/abbreviated scalar options.

Plain argparse ``store`` is last-wins, so ``--seeds 1 --seeds 9`` silently
ran 9 seeds and a repeated ``--output``/``--partial-out`` re-aimed the
artifact at the second path; ``--out`` abbreviated ``--output``.
``--note`` is append and stays repeatable.
"""
import contextlib
import io
import unittest

from alberta_framework.benchmarks import upgd_ipmnist


class DuplicateOptionsTests(unittest.TestCase):
    def run_main(self, argv):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                code = upgd_ipmnist.main(argv)
            except SystemExit as error:
                code = error.code
        return code, stderr.getvalue()

    def test_duplicate_scalar_options_are_refused(self):
        for argv in (
            ["--seeds", "1", "--seeds", "9"],
            ["--output", "a.json", "--output", "b.json"],
            ["--partial-out", "a.json", "--partial-out", "b.json"],
            ["--merge-partials", "a.json", "--merge-partials", "b.json"],
            ["--learners", "upgd_w", "--learners", "adamw"],
        ):
            code, err = self.run_main(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("may only be given once", err)

    def test_abbreviated_option_is_refused(self):
        code, err = self.run_main(["--out", "a.json"])
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)

    def test_repeated_note_still_parses(self):
        # Append stays repeatable: parsing reaches the aggregate-mode guard.
        code, err = self.run_main(["--note", "a", "--note", "b"])
        self.assertEqual(code, 2)
        self.assertIn("direct aggregate output is disabled", err)


if __name__ == "__main__":
    unittest.main()
