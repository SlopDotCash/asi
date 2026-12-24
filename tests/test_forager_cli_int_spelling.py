"""Regression: Forager CLI integer options read plain decimal only."""

import pytest

import alberta_framework.forager_cli as cli


@pytest.mark.parametrize("value", ["+1", "0_1", " 1", "١"])
@pytest.mark.parametrize(
    "option",
    ["--aperture-size", "--steps", "--bootstrap-seed", "--recurrent-hidden-size"],
)
def test_non_plain_integer_spellings_refused(option, value) -> None:
    with pytest.raises(SystemExit) as exc:
        cli._parser().parse_args([option, value])
    assert exc.value.code == 2


@pytest.mark.parametrize("value", ["+1,2", "1,0_2", "1, ٢"])
def test_non_plain_seed_list_spellings_refused(value) -> None:
    with pytest.raises(SystemExit) as exc:
        cli._parser().parse_args(["--seeds", value])
    assert exc.value.code == 2


def test_non_plain_reference_seed_refused() -> None:
    with pytest.raises(SystemExit) as exc:
        cli._parser().parse_args(["--reference-npz", "RTU-PPO:+0:results/data/0.npz"])
    assert exc.value.code == 2


def test_plain_integer_spellings_still_parse() -> None:
    args = cli._parser().parse_args(
        ["--steps", "10", "--seeds", "0,1", "--bootstrap-seed", "-1"]
    )
    assert args.steps == 10
    assert args.seeds == (0, 1)
    assert args.bootstrap_seed == -1
