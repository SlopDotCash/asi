"""Regression tests: scorer --horizon/--seed read plain decimal digits only."""
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCORER = _ROOT / "alberta_framework" / "benchmarks" / "_foragax_open_screen_scorer_v3.py"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(_SCORER), "--payload-root", "p",
         "--result-root", "r", *args],
        capture_output=True, text=True, timeout=60,
    )


@pytest.mark.parametrize("flag", ["--horizon", "--seed"])
@pytest.mark.parametrize("spelling", ["+4", "1_0", " 4", "٤"])
def test_non_plain_spellings_are_refused(flag: str, spelling: str) -> None:
    other = ["--seed", "1"] if flag == "--horizon" else ["--horizon", "4"]
    result = _run(flag, spelling, *other)
    assert result.returncode == 2, result.stderr
    assert "invalid plain integer" in result.stderr


def test_plain_spelling_still_parses() -> None:
    # Plain values parse, then fail the existing positivity check.
    result = _run("--horizon", "0", "--seed", "1")
    assert "horizon and seeds must be non-negative" in result.stderr
