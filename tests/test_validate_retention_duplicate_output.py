"""Regression: validate_retention refuses duplicate/abbreviated --output.

Plain argparse ``store`` is last-wins, so a repeated ``--output``
silently re-aimed the analysis summary write at the second path and
dropped the first, and an abbreviated spelling such as ``--out``
was accepted as ``--output``.
"""
import argparse
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "outputs/action_conditioned_latent_retention"
          / "grid1-2026-10-04/validate_retention.py")


def load_action():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)
             and n.name == "_SingleValueAction"]
    assert nodes, "_SingleValueAction missing from validate_retention"
    ns = {"argparse": argparse}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SCRIPT), "exec"), ns)
    return ns["_SingleValueAction"]


def make_parser():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output", action=load_action(), type=Path, required=True)
    return parser


class DuplicateOptions(unittest.TestCase):
    def test_duplicate_output_refused(self):
        with self.assertRaises(SystemExit) as ctx:
            make_parser().parse_args(["--output", "a.json", "--output", "b.json"])
        self.assertEqual(ctx.exception.code, 2)

    def test_abbreviated_refused(self):
        with self.assertRaises(SystemExit) as ctx:
            make_parser().parse_args(["--out", "a.json"])
        self.assertEqual(ctx.exception.code, 2)

    def test_exact_option_parses(self):
        args = make_parser().parse_args(["--output", "a.json"])
        self.assertEqual(args.output, Path("a.json"))

    def test_script_wires_action_and_no_abbrev(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("allow_abbrev=False", source)
        self.assertIn('"--output", action=_SingleValueAction', source)


if __name__ == "__main__":
    unittest.main()
