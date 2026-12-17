"""The FOV paired-comparison builder defines no arguments.

It used to ignore argv entirely, so a mistyped flag (including
``--help``) silently rebuilt and overwrote the paired-comparison
artifact instead of being refused.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "outputs" / "forager" / "build_fov_paired_comparison.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_fov_paired_comparison", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unknown_arguments_are_refused_before_building() -> None:
    module = _load()
    for argv in (["--help"], ["--dry-run"], ["extra"]):
        assert module.main(argv) == 2
