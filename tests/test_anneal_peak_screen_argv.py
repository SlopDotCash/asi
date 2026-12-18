"""Regression tests for anneal_peak_screen analyze argument handling."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "ipmnist_screening"
    / "anneal_peak_screen"
    / "analyze.py"
)


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["tune", "cfg"],
        ["screen"],
        ["confirm"],
        ["screen", "cfg", "extra"],
        ["confirm", "cfg", "extra"],
        ["bogus", "cfg"],
        ["screen", ""],
    ],
)
def test_unknown_stage_or_wrong_argument_count_refused(args: list[str], tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "usage: analyze.py tune|screen <cfg>|confirm <cfg>" in result.stderr
