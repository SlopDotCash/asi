"""Regression: plasticity_diagnostics integer options read plain decimal only."""
import argparse, ast, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "alberta_framework/benchmarks/plasticity_diagnostics.py"
def load_plain_int():
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_plain_int")
    ns = {"argparse": argparse}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(PROBE), "exec"), ns)
    return ns["_plain_int"]
class PlainIntSpelling(unittest.TestCase):
    def test_non_plain_spellings_refused(self):
        f = load_plain_int()
        for value in ("+2", "0_2", " 2", "2 ", "\u0662", "", "-"):
            with self.subTest(value=value):
                with self.assertRaises((argparse.ArgumentTypeError, ValueError)):
                    f(value)
    def test_plain_spellings_parse(self):
        f = load_plain_int()
        self.assertEqual(f("2"), 2)
        self.assertEqual(f("-2"), -2)
        self.assertEqual(f("0"), 0)
if __name__ == "__main__":
    unittest.main()
