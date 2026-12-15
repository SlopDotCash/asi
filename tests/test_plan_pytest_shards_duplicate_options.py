"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[1]
_PATH = _ROOT / ".github" / "scripts" / "plan_pytest_shards.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "plan_pytest_shards_duplicate_options_test", _PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_duplicate_scalar_option_is_rejected() -> None:
    planner = _load()
    with pytest.raises(SystemExit) as excinfo:
        planner._parser().parse_args(
            [
                "--nodeids", "nodeids.txt",
                "--shards", "2",
                "--shards", "3",
                "--python-version", "3.12",
                "--label", "unit",
            ]
        )
    assert excinfo.value.code == 2


def test_single_scalars_and_repeated_append_still_parse() -> None:
    planner = _load()
    args = planner._parser().parse_args(
        [
            "--nodeids", "nodeids.txt",
            "--shards", "2",
            "--python-version", "3.11",
            "--python-version", "3.12",
            "--label", "unit",
        ]
    )
    assert args.shards == 2
    assert args.python_version == ["3.11", "3.12"]
