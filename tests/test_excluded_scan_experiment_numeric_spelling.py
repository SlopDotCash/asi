"""Regression: excluded-scan experiment integer options read plain decimal only.

Bare ``type=int`` silently accepts non-plain spellings (``+2``, ``0_2``,
surrounding whitespace, non-ASCII digits), so a mistyped seed/count is
recorded as a clean integer in the shard/artifact name.
"""
import argparse
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "outputs/reference_life_control_calibration/discounted-sarsa-decay-2026-10-15/excluded-scan-attempt/experiment.py"


def load_helper():
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name == "_plain_int"]
    assert len(nodes) == 1
    ns = {"argparse": argparse}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(PROBE), "exec"), ns)
    return ns["_plain_int"]


class PlainSpelling(unittest.TestCase):
    def test_non_plain_int_spellings_refused(self):
        f = load_helper()
        for value in ("+2", "0_2", " 2", "2 ", "\u0662", "", "-"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    f(value)

    def test_plain_int_spellings_parse(self):
        f = load_helper()
        self.assertEqual([f("2"), f("-2"), f("0"), f("101")], [2, -2, 0, 101])


if __name__ == "__main__":
    unittest.main()
