"""Abbreviated long options must not be accepted by the COOM smoke CLI."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path("external_runtimes/coom")


def _smoke_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "coom_external_smoke_no_abbrev_test", ROOT / "smoke.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parser_refuses_abbreviated_long_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    smoke = _smoke_module()
    with pytest.raises(SystemExit) as excinfo:
        smoke.main(["--outpu", "/tmp/coom-receipt.json"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments: --outpu" in capsys.readouterr().err
