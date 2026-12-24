"""Regression: v3 open-screen scorer --horizon/--seed read plain decimal only."""
import sys
import pytest
from alberta_framework.benchmarks import _foragax_open_screen_scorer_v3 as scorer
def _argv(horizon="4", seed="1"):
    return ["scorer", "--payload-root", "p", "--result-root", "r",
            "--horizon", horizon, "--seed", seed]
@pytest.mark.parametrize("kwargs", [{"horizon": "+4"}, {"seed": "0_1"},
                                    {"horizon": " 4"}, {"seed": "١"}])
def test_non_plain_spellings_refused(monkeypatch, kwargs):
    monkeypatch.setattr(sys, "argv", _argv(**kwargs))
    with pytest.raises(SystemExit) as exc:
        scorer.main()
    assert exc.value.code == 2
def test_plain_spelling_still_parses(monkeypatch):
    monkeypatch.setattr(sys, "argv", _argv() + ["--help"])
    with pytest.raises(SystemExit) as exc:
        scorer.main()
    assert exc.value.code == 0
