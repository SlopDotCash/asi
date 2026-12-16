"""Regression: continual threshold options read plain finite decimal only."""

import pytest

from alberta_framework.evaluation import continual_multiagent_cli as lane

OPTIONS = (
    "--minimum-reward-uplift-over-frozen",
    "--minimum-coadaptation-uplift",
    "--minimum-recurrent-a-probe-reward",
    "--maximum-mean-forgetting",
    "--maximum-interference-forgetting",
    "--minimum-recurrence-recovery-fraction",
    "--maximum-mean-recurrence-recovery-steps",
    "--maximum-mean-stability-gap",
    "--maximum-update-latency-ms",
)


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("spelling", ["nan", "inf", "+0.5", "0_0.5", " 0.5", "1e999"])
def test_non_plain_float_spellings_refused(option: str, spelling: str) -> None:
    with pytest.raises(SystemExit) as exc:
        lane._parser().parse_args([option, spelling])
    assert exc.value.code == 2


def test_plain_float_spellings_still_parse() -> None:
    args = lane._parser().parse_args(
        ["--maximum-mean-forgetting", "0.25", "--maximum-update-latency-ms", "1e3"]
    )
    assert args.maximum_mean_forgetting == 0.25
    assert args.maximum_update_latency_ms == 1000.0
