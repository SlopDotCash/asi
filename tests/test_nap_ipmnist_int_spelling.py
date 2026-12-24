"""Regression tests: --seed reads plain decimal digits only."""

import pytest

from alberta_framework.benchmarks.nap_ipmnist import main


@pytest.mark.parametrize("spelling", ["1_0", "+5", " 5", "٥"])
def test_non_plain_seed_spellings_are_refused(spelling: str) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--catalog", "--seed", spelling])
    assert caught.value.code == 2


def test_plain_seed_still_parses() -> None:
    assert main(["--catalog", "--seed", "5"]) == 0
    assert main(["--catalog", "--seed", "-1"]) == 0
