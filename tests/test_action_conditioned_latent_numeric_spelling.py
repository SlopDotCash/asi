"""Regression: action-conditioned latent integer options read plain decimal only."""
import argparse
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "alberta_framework/benchmarks/action_conditioned_latent.py"


def load_helper():
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name == "_plain_int"]
    ns = {"argparse": argparse}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(PROBE), "exec"), ns)
    return ns["_plain_int"]


class PlainSpelling(unittest.TestCase):
    def test_non_plain_spellings_refused(self):
        f = load_helper()
        for value in ("+256", "2_56", " 256", "256 ", "\u0662\u0665\u0666", "", "-"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    f(value)

    def test_plain_spellings_parse(self):
        f = load_helper()
        self.assertEqual([f("256"), f("-2"), f("0")], [256, -2, 0])


if __name__ == "__main__":
    unittest.main()
