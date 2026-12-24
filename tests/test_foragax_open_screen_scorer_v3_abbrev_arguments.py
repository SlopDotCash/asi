"""The _foragax_open_screen_scorer_v3 CLI must refuse abbreviated long options."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "alberta_framework/benchmarks/_foragax_open_screen_scorer_v3.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(_SCRIPT), *args],
                          capture_output=True, text=True, timeout=60, cwd=_ROOT)


def test_abbreviated_payload_root_refused() -> None:
    result = _run("--pay", "payload", "--result-root", "r", "--horizon", "1", "--seed", "0")
    assert result.returncode == 2, result.stdout + result.stderr


def test_exact_help_still_runs() -> None:
    result = _run("--help")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--payload-root" in result.stdout
