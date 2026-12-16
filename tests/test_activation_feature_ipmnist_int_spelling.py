"""Regression tests: integer options read plain decimal digits only."""

import pytest

from alberta_framework.benchmarks import activation_feature_ipmnist as lane


def _args(seed: str) -> list[str]:
    return [
        "--arm", "smooth_leaky",
        "--seed", seed,
        "--output", "out.json",
    ]


@pytest.mark.parametrize("spelling", ["+0", "0_0", " 0", "٠"])
def test_non_plain_seed_spellings_are_refused(spelling: str, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        lane._parser().parse_args(_args(spelling))
    assert caught.value.code == 2
    assert "invalid plain integer" in capsys.readouterr().err


def test_plain_spelling_still_parses() -> None:
    args = lane._parser().parse_args(_args("0"))
    assert args.seed == 0
    assert args.tasks == 200
    assert args.task_length == 5000
