"""Duplicate scalar options must fail closed instead of last-wins.

The action class is extracted from the CLI module instead of importing
it, so this test stays light (the CLI module pulls in the JAX /
benchmark stack at import time).
"""

import argparse
import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PATH = _ROOT / "alberta_framework" / "forager_cli.py"
_SCALAR_OPTIONS = ['--actor-epsilon', '--actor-gradient-clip-norm', '--actor-hidden-sizes', '--actor-lambda', '--actor-step-size', '--alberta-seed-mode', '--aperture-size', '--autostep-tau', '--bootstrap-resamples', '--bootstrap-seed', '--bounder-kappa', '--critic-hidden-sizes', '--critic-lambda', '--critic-step-size', '--final-window', '--freeze-after-steps', '--gamma', '--hidden-sizes', '--jax-chunk-size', '--meta-step-size', '--metric', '--output', '--preset', '--record-every', '--recurrent-hidden-size', '--recurrent-input-scale', '--recurrent-scale', '--recurrent-update-bias', '--reference-config-path', '--reference-source-commit', '--reference-source-repository', '--reward-trace-decays', '--seeds', '--sparsity', '--steps', '--td-error-clip', '--td-error-normalizer-decay', '--temperature']


def _load_action():
    tree = ast.parse(_PATH.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "_SingleValueAction":
            namespace = {"argparse": argparse}
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(_PATH), "exec"), namespace)
            return namespace["_SingleValueAction"]
    raise AssertionError("_SingleValueAction not found in " + str(_PATH))


def test_scalar_options_use_single_value_action():
    tree = ast.parse(_PATH.read_text())
    guarded = set()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            continue
        if any(
            kw.arg == "action"
            and isinstance(kw.value, ast.Name)
            and kw.value.id == "_SingleValueAction"
            for kw in node.keywords
        ):
            guarded.add(node.args[0].value)
    assert guarded == set(_SCALAR_OPTIONS)


def test_duplicate_scalar_option_is_rejected(capsys):
    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma", type=float, action=_load_action())
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--gamma", "0.9", "--gamma", "0.8"])
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err


def test_single_scalar_option_still_parses():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma", type=float, action=_load_action())
    args = parser.parse_args(["--gamma", "0.9"])
    assert args.gamma == 0.9
