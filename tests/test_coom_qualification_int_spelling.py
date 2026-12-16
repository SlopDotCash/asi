"""Regression tests: integer options read plain decimal digits only."""

import pytest

from alberta_framework.benchmarks import coom_qualification as lane


@pytest.mark.parametrize("spelling", ["1_0", "+4", " 4", "٤"])
def test_non_plain_steps_per_task_spellings_are_refused(spelling: str) -> None:
    with pytest.raises(SystemExit) as caught:
        lane.main(["--catalog-only", "--steps-per-task", spelling])
    assert caught.value.code == 2


def test_plain_spelling_still_parses(capsys: pytest.CaptureFixture[str]) -> None:
    assert lane.main(["--catalog-only", "--steps-per-task", "4"]) == 0
    assert capsys.readouterr().out.strip()
    assert lane._plain_int("-1") == -1
