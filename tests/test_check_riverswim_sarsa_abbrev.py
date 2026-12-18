"""Abbreviated long options for the RiverSwim SARSA checker CLI."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.unit


def _checker() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "tools" / "check_riverswim_sarsa.py"
    spec = importlib.util.spec_from_file_location("check_riverswim_sarsa", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("argv", [["--hel"], ["--he"], ["--h"]])
def test_abbreviated_help_is_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _checker().main(argv)
    assert excinfo.value.code == 2


def test_exact_help_still_works() -> None:
    with pytest.raises(SystemExit) as excinfo:
        _checker().main(["--help"])
    assert excinfo.value.code == 0
