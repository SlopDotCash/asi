"""Abbreviated long options must not be accepted by the IPMNIST prereg CLI."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DRIVER_PATH = _ROOT / ".github" / "scripts" / "ipmnist_prereg.py"


def _load_driver() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "ipmnist_prereg_no_abbrev_test", _DRIVER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parser_refuses_abbreviated_long_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    driver = _load_driver()
    with pytest.raises(SystemExit) as excinfo:
        driver.main(
            [
                "validate",
                "--protocol",
                "issue51",
                "--root",
                "/tmp",
                "--runner-receipt",
                "/tmp/receipt.json",
                "--source",
                "source",
                "--tree",
                "tree",
                "--uv-lock-sha256",
                "uv-lock",
                "--output",
                "/tmp/output.json",
                "--protoco",
                "issue51",
            ]
        )
    assert excinfo.value.code == 2
    assert "unrecognized arguments: --protoco" in capsys.readouterr().err
