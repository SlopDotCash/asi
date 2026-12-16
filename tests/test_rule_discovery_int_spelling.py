"""Regression tests: integer options read plain decimal digits only."""

import pytest

from alberta_framework.benchmarks import rule_discovery as lane


@pytest.mark.parametrize("spelling", ["1_0", "+4", " 4", "٤"])
def test_non_plain_spellings_are_refused(spelling: str, tmp_path) -> None:
    with pytest.raises(SystemExit) as caught:
        lane.main(["search", "--out", str(tmp_path / "out.json"),
                   "--n-random", spelling])
    assert caught.value.code == 2


def test_plain_spelling_still_parses() -> None:
    assert lane._plain_int("32") == 32
    assert lane._plain_int("-1") == -1
