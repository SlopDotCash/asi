"""Regression: lambda summarize refuses duplicate/abbreviated options.

Plain argparse ``store`` is last-wins, so a repeated ``--out`` silently
re-aimed the summary write at the second path and dropped the first,
and an abbreviated spelling such as ``--rec`` was accepted as
``--records``.
"""

from __future__ import annotations

import argparse
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    ROOT
    / "outputs/reference_life_control_calibration"
    / "discounted-sarsa-lambda-2026-10-15/summarize.py"
)
OPTIONS = ("--records", "--inputs", "--source-root", "--out")


def load_action():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_SingleValueAction"
    ]
    assert nodes, "_SingleValueAction missing from lambda summarize"
    ns = {"argparse": argparse}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SCRIPT), "exec"), ns)
    return ns["_SingleValueAction"]


def make_parser():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for option in OPTIONS:
        parser.add_argument(option, action=load_action(), type=Path)
    return parser


class DuplicateOptions(unittest.TestCase):
    def test_duplicate_option_refused(self):
        for option in OPTIONS:
            with self.subTest(option=option), self.assertRaises(SystemExit) as ctx:
                make_parser().parse_args([option, "a", option, "b"])
            self.assertEqual(ctx.exception.code, 2)

    def test_abbreviated_refused(self):
        with self.assertRaises(SystemExit) as ctx:
            make_parser().parse_args(["--rec", "a"])
        self.assertEqual(ctx.exception.code, 2)

    def test_exact_options_parse(self):
        args = make_parser().parse_args(
            ["--records", "r", "--inputs", "i", "--out", "o.json"]
        )
        self.assertEqual(args.records, Path("r"))
        self.assertEqual(args.out, Path("o.json"))

    def test_script_wires_action_and_no_abbrev(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("allow_abbrev=False", source)
        for option in OPTIONS:
            self.assertIn(f'"{option}", action=_SingleValueAction', source)


if __name__ == "__main__":
    unittest.main()
