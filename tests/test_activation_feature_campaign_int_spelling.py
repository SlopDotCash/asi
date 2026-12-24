"""Regression tests: --seed reads plain decimal digits only."""

import pytest

from alberta_framework.evaluation import activation_feature_campaign as lane


def _args(seed: str) -> list[str]:
    return [
        "run-shard",
        "--stage", lane.STAGE_ROSTER[0],
        "--arm", lane.ARM_ROSTER[0],
        "--seed", seed,
    ]


@pytest.mark.parametrize(
    "spelling",
    ["+3975019531", "3_975019531", " 3975019531", "٣٩٧٥٠١٩٥٣١"],
)
def test_non_plain_seed_spellings_are_refused(spelling: str, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        lane._parser().parse_args(_args(spelling))
    assert caught.value.code == 2
    assert "invalid plain integer" in capsys.readouterr().err


def test_plain_spelling_still_parses() -> None:
    args = lane._parser().parse_args(_args(str(lane.ALL_SEEDS[0])))
    assert args.seed == lane.ALL_SEEDS[0]
