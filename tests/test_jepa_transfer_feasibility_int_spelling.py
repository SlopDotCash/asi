"""Regression tests: integer options read plain decimal digits only."""

import pytest

from alberta_framework.benchmarks import jepa_transfer_feasibility as lane


@pytest.mark.parametrize("spelling", ["2_56", "+256", " 256", "٢٥٦"])
def test_non_plain_steps_spellings_are_refused(spelling: str) -> None:
    with pytest.raises(SystemExit) as caught:
        lane.main(["--steps", spelling])
    assert caught.value.code == 2


@pytest.mark.parametrize(
    "option", ["--phase-length", "--pretraining-steps",
               "--warmup-steps", "--exploration-period"])
def test_non_plain_other_integer_options_are_refused(option: str) -> None:
    with pytest.raises(SystemExit) as caught:
        lane.main([option, "1_0"])
    assert caught.value.code == 2


def test_plain_spelling_still_parses() -> None:
    # A plain 0 parses, then the frozen protocol bounds refuse it.
    with pytest.raises(ValueError):
        lane.main(["--steps", "0"])
    assert lane._plain_int("-1") == -1
