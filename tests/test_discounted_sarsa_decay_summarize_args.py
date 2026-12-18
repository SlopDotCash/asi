"""Regression tests for discounted SARSA decay summarize argument count."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs/reference_life_control_calibration"
    / "discounted-sarsa-decay-2026-10-15/summarize.py"
)


@pytest.mark.parametrize(
    "args", [[], ["records"], ["records", "out.json", "extra"], ["records", "out.json", "--dry-run"]]
)
def test_wrong_argument_count_refused_before_any_work(args: list[str], tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), *args], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "usage: summarize.py <records-root> <out>" in result.stderr
    assert result.stdout == ""
    assert not (tmp_path / "out.json").exists()
