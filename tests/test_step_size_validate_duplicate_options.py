"""fix(step-size-validate): refuse duplicate or abbreviated options instead of last-wins regression.

Plain argparse ``store`` is last-wins and ``store_true`` accepts a
flag twice, and abbreviated long options are accepted by default, so
a repeated/abbreviated option silently re-aimed the run.
"""
import argparse
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/reference_life_control_calibration/discounted-sarsa-step-size-2026-10-15/validate.py"
SCALARS = ('--records', '--inputs', '--source-root', '--out', '--preregistration')
FLAGS = ()


def load_actions():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)
             and n.name in ("_SingleValueAction", "_SingleFlagAction")]
    assert nodes, "single-option actions missing"
    ns = {"argparse": argparse}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SCRIPT), "exec"), ns)
    return ns


def make_parser():
    ns = load_actions()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for option in SCALARS:
        parser.add_argument(option, action=ns["_SingleValueAction"], type=Path)
    for option in FLAGS:
        parser.add_argument(option, action=ns["_SingleFlagAction"])
    return parser


class DuplicateOptions(unittest.TestCase):
    def test_duplicate_scalar_refused(self):
        for option in SCALARS:
            with self.subTest(option=option), self.assertRaises(SystemExit) as ctx:
                make_parser().parse_args([option, "a", option, "b"])
            self.assertEqual(ctx.exception.code, 2)

    def test_duplicate_flag_refused(self):
        for option in FLAGS:
            with self.subTest(option=option), self.assertRaises(SystemExit) as ctx:
                make_parser().parse_args([option, option])
            self.assertEqual(ctx.exception.code, 2)

    def test_abbreviated_refused(self):
        with self.assertRaises(SystemExit) as ctx:
            make_parser().parse_args(['--rec', 'a'])
        self.assertEqual(ctx.exception.code, 2)

    def test_exact_options_parse(self):
        args = make_parser().parse_args(['--records', 'r', '--inputs', 'i', '--source-root', 's', '--out', 'o', '--preregistration', 'p'])
        self.assertTrue(args)

    def test_script_wires_actions_and_no_abbrev(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("allow_abbrev=False", source)
        for option in SCALARS:
            self.assertIn(f'"{option}", action=_SingleValueAction', source)
        for option in FLAGS:
            self.assertIn(f'"{option}", action=_SingleFlagAction', source)


if __name__ == "__main__":
    unittest.main()
