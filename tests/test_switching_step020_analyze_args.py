"""Regression tests for switching prototype step020 analyze argument count."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs/reference_life_control_calibration"
    / "switching-prototype-step020-2026-11-02/analyze.py"
)


@pytest.mark.parametrize("args", [[], ["probe", "parent", "extra"], ["probe", "parent", "--dry-run"]])
def test_wrong_argument_count_refused_before_any_work(args: list[str], tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), *args], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "usage: analyze.py <probe-evidence-dir> [<parent-evidence-dir>]" in result.stderr
    assert result.stdout == ""
