"""Regression: V8 delayed-remap runner refuses duplicate/abbreviated scalar options.

Plain argparse ``store`` is last-wins, so a repeated ``--out`` or ``--data-home`` silently
re-aimed the run at the second value and dropped the first, and an
abbreviated spelling such as ``--ou`` was accepted as ``--out``.
"""
import argparse
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "outputs/new_directions/V8_delayed_remap_runner.py"


def load_action():
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)
             and n.name == "_SingleValueAction"]
    assert nodes, "_SingleValueAction missing from runner"
    ns = {"argparse": argparse}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(RUNNER), "exec"), ns)
    return ns["_SingleValueAction"]


def make_parser():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--out", action=load_action(), type=Path, required=True)
    parser.add_argument("--data-home", action=load_action(), type=Path, default=None)
    return parser


class DuplicateOptions(unittest.TestCase):
    def test_duplicate_scalar_refused(self):
        for argv in (["--out", "a.json", "--out", "b.json"],
             ["--out", "a.json", "--data-home", "x", "--data-home", "y"]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as ctx:
                    make_parser().parse_args(argv)
                self.assertEqual(ctx.exception.code, 2)

    def test_abbreviated_refused(self):
        with self.assertRaises(SystemExit) as ctx:
            make_parser().parse_args(["--ou", "a.json"])
        self.assertEqual(ctx.exception.code, 2)

    def test_exact_options_parse(self):
        args = make_parser().parse_args(["--out", "a.json", "--data-home", "x"])
        self.assertEqual(str(args.out), "a.json")

    def test_runner_wires_action_and_no_abbrev(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn("allow_abbrev=False", source)
        self.assertIn('"--out", action=_SingleValueAction', source)
        self.assertIn('"--data-home", action=_SingleValueAction', source)


if __name__ == "__main__":
    unittest.main()
