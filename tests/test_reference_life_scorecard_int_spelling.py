"""Regression tests: --seed reads plain decimal digits only."""

import pytest

from alberta_framework.benchmarks import reference_life_scorecard as lane


def _args(seed: str) -> list[str]:
    return [
        "run-shard",
        "--environment", lane.ENVIRONMENT_ROSTER[0],
        "--arm", lane.ARM_ROSTER[0],
        "--seed", seed,
        "--output", "out.json",
    ]


@pytest.mark.parametrize(
    "spelling", ["+70000", "7_0000", " 70000", "٧٠٠٠٠"]
)
def test_non_plain_seed_spellings_are_refused(spelling: str, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        lane._parser().parse_args(_args(spelling))
    assert caught.value.code == 2
    assert "invalid plain integer" in capsys.readouterr().err


def test_plain_spelling_still_parses() -> None:
    args = lane._parser().parse_args(_args(str(lane.SEED_ROSTER[0])))
    assert args.seed == lane.SEED_ROSTER[0]
