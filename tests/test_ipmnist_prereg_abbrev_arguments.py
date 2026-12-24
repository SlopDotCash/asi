"""ipmnist_prereg must refuse abbreviated long options, incl. subcommands."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / ".github/scripts/ipmnist_prereg.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(_SCRIPT), *args],
                          capture_output=True, text=True, timeout=60, cwd=_ROOT)


def test_abbreviated_subcommand_option_refused() -> None:
    result = _run("validate", "--prot", "x")
    assert result.returncode == 2, result.stdout + result.stderr


def test_abbreviated_top_level_help_refused() -> None:
    result = _run("--hel")
    assert result.returncode == 2, result.stdout + result.stderr


def test_exact_help_still_runs() -> None:
    result = _run("--help")
    assert result.returncode == 0, result.stdout + result.stderr
