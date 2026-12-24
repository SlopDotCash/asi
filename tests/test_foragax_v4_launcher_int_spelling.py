"""Regression: v4 launcher --max-steps reads plain decimal digits only."""
import sys
import pytest
from alberta_framework.benchmarks import _official_foragax_v4_launcher as launcher
def _argv(max_steps):
    return ["launcher", "--python", "p", "--python-flag", "-I",
            "--trusted-python-path", "t", "--trusted-python-path-mode", "m",
            "--entrypoint", "e", "--config", "c", "--index", "i",
            "--save-path", "s", "--checkpoint-path", "k",
            "--stdout-log", "o", "--stderr-log", "e2",
            "--export-format", "f", "--max-steps", max_steps]
@pytest.mark.parametrize("spelling", ["+4", "1_0", " 4", "٤"])
def test_non_plain_spellings_refused(monkeypatch, spelling):
    monkeypatch.setattr(sys, "argv", _argv(spelling))
    with pytest.raises(SystemExit) as exc:
        launcher._arguments()
    assert exc.value.code == 2
def test_plain_spelling_still_parses(monkeypatch):
    monkeypatch.setattr(sys, "argv", _argv("4"))
    assert launcher._arguments().max_steps == 4
