"""Regression tests: integer options read plain decimal digits only."""

import pytest

from alberta_framework.benchmarks.micro_continual import main


@pytest.mark.parametrize("spelling", ["1_0", "+5", " 5", "٥"])
def test_non_plain_seed_spellings_are_refused(spelling: str) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["run", "--family", "recurrence", "--arm", "sgd_raw",
              "--seed", spelling, "--out", "unused"])
    assert caught.value.code == 2


def test_non_plain_stream_option_is_refused() -> None:
    with pytest.raises(SystemExit) as caught:
        main(["run", "--family", "recurrence", "--arm", "sgd_raw",
              "--seed", "5", "--out", "unused", "--dim", "7_84"])
    assert caught.value.code == 2
