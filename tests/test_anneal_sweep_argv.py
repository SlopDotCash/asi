"""Regression tests for wave_identmap50_r_idet003_s005625_anneal_sweep analyze argument handling."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "outputs/ipmnist_screening/wave_identmap50_r_idet003_s005625_anneal_sweep/analyze.py"


@pytest.mark.parametrize("args", [["tune"], ["screen"], ["--dry-run"], ["extra", "args"]])
def test_unknown_or_extra_arguments_refused_before_any_work(args: list[str], tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), *args], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "usage: analyze.py (no arguments" in result.stderr
    assert result.stdout == ""
