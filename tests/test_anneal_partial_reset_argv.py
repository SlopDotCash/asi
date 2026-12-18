"""Regression tests for anneal_partial_reset_screen analyze argument handling."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "ipmnist_screening"
    / "anneal_partial_reset_screen"
    / "analyze.py"
)


@pytest.mark.parametrize(
    "args",
    [[], ['tune', 'extra'], ['screen'], ['confirm'], ['screen', 'cfg', 'extra'], ['confirm', 'cfg', 'extra'], ['tunee', 'cfg'], ['SCREEN', 'cfg'], ['']],
)
def test_unknown_or_extra_arguments_refused_before_any_work(
    args: list[str], tmp_path: Path
) -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "usage: analyze.py tune|screen|confirm [cfg]" in result.stderr
    assert not list(tmp_path.rglob("TUNE_DECISION"))
