"""Regression: CORA catalog CLI refuses abbreviated long options."""
import contextlib
import io
import unittest

from alberta_framework.benchmarks.cora_development import main


class CoraDevelopmentCliAbbrev(unittest.TestCase):
    def test_abbreviated_catalog_refused(self):
        for argv in (["--cat"], ["--cata"], ["--hel"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        main(argv)
                self.assertEqual(ctx.exception.code, 2)

    def test_exact_catalog_still_works(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--catalog"]), 0)


if __name__ == "__main__":
    unittest.main()
