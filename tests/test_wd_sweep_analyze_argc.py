"""Regression tests for wd_sweep_screen analyze argument count."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "outputs/ipmnist_screening/wd_sweep_screen/analyze.py"


@pytest.mark.parametrize("args", [[], ["tune", "extra"], ["final", "--dry-run"], ["screen", "x", "y"]])
def test_wrong_argument_count_refused_before_any_work(args: list[str], tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), *args], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "usage: analyze.py tune|tiebreak|screen|final" in result.stderr
    assert result.stdout == ""
