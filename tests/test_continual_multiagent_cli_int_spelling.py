"""Regression tests: integer options read plain decimal digits only."""

import pytest

from alberta_framework.evaluation import continual_multiagent_cli as lane

OPTIONS = (
    "--seed-start",
    "--seed-count",
    "--bootstrap-resamples",
    "--bootstrap-seed",
)


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("spelling", ["+1", "1_0", " 1", "١"])
def test_non_plain_spellings_are_refused(option: str, spelling: str, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        lane._parser().parse_args([option, spelling])
    assert caught.value.code == 2
    assert "invalid plain integer" in capsys.readouterr().err


def test_plain_spellings_still_parse() -> None:
    args = lane._parser().parse_args(
        ["--seed-start", "30", "--seed-count", "30",
         "--bootstrap-resamples", "10000", "--bootstrap-seed", "2026073000"]
    )
    assert args.seed_start == 30
    assert args.seed_count == 30
    assert args.bootstrap_resamples == 10000
    assert args.bootstrap_seed == 2026073000
