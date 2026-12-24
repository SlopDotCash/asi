"""Regression tests for s02_wd0_ridge_200task analyze argument handling."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "ipmnist_screening"
    / "s02_wd0_ridge_200task"
    / "analyze.py"
)


@pytest.mark.parametrize("args", [["--help"], ["confirm"], ["extra"], [""]])
def test_unknown_arguments_refused_before_any_work(
    args: list[str], tmp_path: Path
) -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "usage: analyze.py" in result.stderr
    assert "BARS:" not in result.stdout
