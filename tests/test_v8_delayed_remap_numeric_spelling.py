"""Regression: V8 runner numeric options and onset pairs read plain decimal only."""
import argparse
import ast
import math
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "outputs/new_directions/V8_delayed_remap_runner.py"


def load_helpers():
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name in {"_plain_int", "_plain_float", "_plain_onset"})
             or (isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "_PLAIN_FLOAT"
                         for t in n.targets))]
    ns = {"argparse": argparse, "math": math, "re": re}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(PROBE), "exec"), ns)
    return ns


class PlainSpelling(unittest.TestCase):
    def test_non_plain_int_spellings_refused(self):
        f = load_helpers()["_plain_int"]
        for value in ("+2", "0_2", " 2", "2 ", "\u0662", "", "-"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    f(value)

    def test_plain_int_spellings_parse(self):
        f = load_helpers()["_plain_int"]
        self.assertEqual([f("2"), f("-2"), f("0"), f("101")], [2, -2, 0, 101])

    def test_non_plain_float_spellings_refused(self):
        f = load_helpers()["_plain_float"]
        for value in ("+0.5", "0_5", " 0.5", "0.5 ", "nan", "inf", "-inf",
                      "1e999", "", ".", "1_0.5"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    f(value)

    def test_onset_pairs(self):
        f = load_helpers()["_plain_onset"]
        self.assertEqual(f("200:0.619"), (200, 0.619))
        for value in ("200", "200:0.619:1", "+200:0.619", "200:nan",
                      "200:0_619", ":0.619", "200:"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    f(value)

    def test_plain_float_spellings_parse(self):
        f = load_helpers()["_plain_float"]
        self.assertEqual(f("0.5"), 0.5)
        self.assertEqual(f("-2"), -2.0)
        self.assertEqual(f("1e-3"), 0.001)


if __name__ == "__main__":
    unittest.main()
