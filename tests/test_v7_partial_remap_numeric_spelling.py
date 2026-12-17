"""Regression: V7 runner numeric options read plain decimal only."""
import argparse
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "outputs/new_directions/V7_partial_remap_runner.py"


def load_helpers():
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in ("_plain_int", "_plain_float")]
    ns = {"argparse": argparse, "re": re}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(RUNNER), "exec"), ns)
    return ns


class PlainSpelling(unittest.TestCase):
    def test_non_plain_int_spellings_refused(self):
        f = load_helpers()["_plain_int"]
        for value in ("+2", "0_2", " 2", "2 ", "\u0662", "", "-", "02"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    f(value)

    def test_plain_int_spellings_parse(self):
        f = load_helpers()["_plain_int"]
        self.assertEqual([f("2"), f("-2"), f("0"), f("101")], [2, -2, 0, 101])

    def test_non_plain_float_spellings_refused(self):
        f = load_helpers()["_plain_float"]
        for value in ("nan", "inf", "-inf", "1_0.5", "+0.5", " 0.5", ".5", "5.", ""):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    f(value)

    def test_plain_float_spellings_parse(self):
        f = load_helpers()["_plain_float"]
        self.assertEqual([f("0"), f("0.62"), f("1.0"), f("-0.5")],
                         [0.0, 0.62, 1.0, -0.5])


if __name__ == "__main__":
    unittest.main()
