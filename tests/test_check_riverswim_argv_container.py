"""Regression: check_riverswim_sarsa main requires exact argv container."""
import argparse
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "tools/check_riverswim_sarsa.py"


def load_helper(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name == "_require_argv"]
    ns = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns["_require_argv"]


class ExactArgv(unittest.TestCase):
    def test_hostile_containers_refused(self):
        require = load_helper(MODULE)
        parser = argparse.ArgumentParser()
        for argv in ({"--help": 1}, {"--help"}, "--help", b"--help", [1, 2], 5):
            with self.subTest(argv=repr(argv)):
                with self.assertRaises(SystemExit) as ctx:
                    require(parser, argv)
                self.assertEqual(ctx.exception.code, 2)

    def test_valid_containers_pass(self):
        require = load_helper(MODULE)
        parser = argparse.ArgumentParser()
        for argv in (None, [], ["--help"], ("record.json",)):
            require(parser, argv)


if __name__ == "__main__":
    unittest.main()
