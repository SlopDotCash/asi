"""Regression tests: --seed reads plain decimal digits only."""

import pytest

from alberta_framework.evaluation import bimu_matched_campaign as lane


def _args(seed: str) -> list[str]:
    return [
        "run-shard",
        "--root", ".",
        "--arm", "bimu",
        "--seed", seed,
    ]


@pytest.mark.parametrize(
    "spelling", ["+157001", "157_001", " 157001", "١٥٧٠٠١"]
)
def test_non_plain_seed_spellings_are_refused(spelling: str, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        lane._parser().parse_args(_args(spelling))
    assert caught.value.code == 2
    assert "invalid plain integer" in capsys.readouterr().err


def test_plain_spelling_still_parses() -> None:
    args = lane._parser().parse_args(_args("157001"))
    assert args.seed == 157001
