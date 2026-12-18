"""Regression tests for crossval_gauss argument handling."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "rule_discovery"
    / "crossval_gauss.py"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("crossval_gauss", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_extra_arguments_refused_before_any_work(tmp_path: Path) -> None:
    out = tmp_path / "crossval.json"
    module = _load()
    assert module.main(["search.json", str(out), "--bogus"]) == 2
    assert not out.exists()


def test_missing_and_blank_arguments_are_usage_errors(tmp_path: Path) -> None:
    module = _load()
    assert module.main([]) == 2
    assert module.main(["search.json"]) == 2
    assert module.main(["", str(tmp_path / "crossval.json")]) == 2
    assert module.main(["search.json", ""]) == 2
