"""Regression tests: integer options read plain decimal digits only."""

import pytest

from alberta_framework.benchmarks.upgd_ipmnist import main_v2_compat


@pytest.mark.parametrize(
    "argv",
    [
        ["--seeds", "1_0"],
        ["--seed-start", "+5"],
        ["--n-tasks", " 5"],
        ["--task-length", "٥"],
        ["--progress-every", "1_0"],
        ["--partial-out", "shard.json", "--seed-list", "1_0"],
        ["--partial-out", "shard.json", "--seed-list", "1, 2"],
    ],
)
def test_non_plain_integer_spellings_are_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main_v2_compat(argv)
    assert caught.value.code == 2


def test_plain_integers_still_parse() -> None:
    # Plain values parse, then hit the disabled direct-aggregate check.
    with pytest.raises(SystemExit) as caught:
        main_v2_compat(["--seeds", "1", "--seed-start", "-1"])
    assert caught.value.code == 2
