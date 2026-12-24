"""Regression: continual multiagent integer options read plain decimal only."""
import argparse
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "alberta_framework/evaluation/continual_multiagent_cli.py"


def load_helper(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name == "_plain_int"]
    ns = {"argparse": argparse}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns["_plain_int"]


class PlainSpelling(unittest.TestCase):
    def test_non_plain_spellings_refused(self):
        plain_int = load_helper(MODULE)
        for value in ("+30", "3_0", " 30", "30 ", "٣٠", "", "-"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    plain_int(value)

    def test_plain_spellings_parse(self):
        plain_int = load_helper(MODULE)
        self.assertEqual(
            [plain_int("30"), plain_int("-2"), plain_int("0")], [30, -2, 0])


if __name__ == "__main__":
    unittest.main()
