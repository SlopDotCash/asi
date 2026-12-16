"""Regression tests: integer options read plain decimal digits only."""

import pytest

from alberta_framework.benchmarks import adamo_diagnostic as lane


@pytest.mark.parametrize("spelling", ["1_0", "+1", " 1", "١"])
def test_non_plain_seed_spellings_are_refused(spelling: str) -> None:
    with pytest.raises(SystemExit) as caught:
        lane.main(["--catalog", "--seed", spelling])
    assert caught.value.code == 2


def test_plain_spelling_still_parses(capsys: pytest.CaptureFixture[str]) -> None:
    assert lane.main(["--catalog", "--seed", "0"]) == 0
    assert capsys.readouterr().out.strip()
    assert lane._plain_int("-1") == -1
