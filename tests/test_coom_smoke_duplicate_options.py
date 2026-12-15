"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[1]
_PATH = _ROOT / "external_runtimes" / "coom" / "smoke.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "coom_smoke_duplicate_options_test", _PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_duplicate_scalar_option_is_rejected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    lane = _load()
    with pytest.raises(SystemExit) as excinfo:
        lane.main(["--output", "a.json", "--output", "b.json"])
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err
