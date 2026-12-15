"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[1]
_PATH = _ROOT / "alberta_framework" / "benchmarks" / "_foragax_open_screen_scorer_v3.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_foragax_open_screen_scorer_v3_duplicate_options_test", _PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_duplicate_scalar_option_is_rejected(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lane = _load()
    monkeypatch.setattr(sys, "argv", ["prog", "--payload-root", "a", "--result-root", "r", "--horizon", "1", "--horizon", "2", "--seed", "1"])
    with pytest.raises(SystemExit) as excinfo:
        lane.main()
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err
