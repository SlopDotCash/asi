"""Abbreviated long options must not be accepted by the CI shard planner CLI."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PLANNER_PATH = _ROOT / ".github" / "scripts" / "plan_pytest_shards.py"


def _load_planner() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "plan_pytest_shards_no_abbrev_test", _PLANNER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parser_refuses_abbreviated_long_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    planner = _load_planner()
    with pytest.raises(SystemExit) as excinfo:
        planner.main(
            [
                "--nodeids",
                "/tmp/nodeids.txt",
                "--shards",
                "2",
                "--python-version",
                "3.12",
                "--label",
                "unit",
                "--nodeid",
                "/tmp/other.txt",
            ]
        )
    assert excinfo.value.code == 2
    assert "unrecognized arguments: --nodeid" in capsys.readouterr().err
