"""Regression: nb_ensemble_analyze refuses duplicate/abbreviated scalar options.

Plain argparse ``store`` is last-wins, so a repeated ``--seed`` (or
``--ensemble``/``--champion``/``--nb``) silently re-aimed the analysis
at the second value and dropped the first, and an abbreviated
spelling such as ``--see`` was accepted as ``--seed``.
"""
import argparse
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/ipmnist_screening/nb_ensemble/nb_ensemble_analyze.py"


def load_action():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)
             and n.name == "_SingleValueAction"]
    assert nodes, "_SingleValueAction missing from nb_ensemble_analyze"
    ns = {"argparse": argparse}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SCRIPT), "exec"), ns)
    return ns["_SingleValueAction"]


def make_parser():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--ensemble", action=load_action(), default="nb_ensemble_champion")
    parser.add_argument("--champion", action=load_action(), default="sigma0_shiftnorm_d099")
    parser.add_argument("--nb", action=load_action(), default="naive_bayes")
    parser.add_argument("--seed", action=load_action(), type=int, default=0)
    return parser


class DuplicateOptions(unittest.TestCase):
    def test_duplicate_scalar_refused(self):
        for argv in (
            ["--seed", "1", "--seed", "2"],
            ["--ensemble", "a", "--ensemble", "b"],
            ["--champion", "a", "--champion", "b"],
            ["--nb", "a", "--nb", "b"],
        ):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as ctx:
                    make_parser().parse_args(argv)
                self.assertEqual(ctx.exception.code, 2)

    def test_abbreviated_refused(self):
        with self.assertRaises(SystemExit) as ctx:
            make_parser().parse_args(["--see", "3"])
        self.assertEqual(ctx.exception.code, 2)

    def test_exact_options_parse(self):
        args = make_parser().parse_args(["--seed", "7"])
        self.assertEqual(args.seed, 7)
        self.assertEqual(args.ensemble, "nb_ensemble_champion")

    def test_script_wires_action_and_no_abbrev(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("allow_abbrev=False", source)
        for option in ("--ensemble", "--champion", "--nb", "--seed"):
            self.assertIn(f'"{option}", action=_SingleValueAction', source)


if __name__ == "__main__":
    unittest.main()
