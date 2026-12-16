"""Regression: IPMNIST frontier --threshold reads plain finite decimal only."""

import pytest

from alberta_framework.benchmarks.ipmnist_campaign_tools import _parser


def _frontier_args(threshold: str) -> list[str]:
    return [
        "frontier",
        "--screen-dir",
        "screen",
        "--confirm-dir",
        "confirm",
        "--threshold",
        threshold,
    ]


@pytest.mark.parametrize(
    "value", ["nan", "inf", "-inf", "+0.5", "0_0.5", " 0.5", "٠.٥", "1e999"]
)
def test_non_plain_threshold_spellings_refused(value) -> None:
    with pytest.raises(SystemExit) as exc:
        _parser().parse_args(_frontier_args(value))
    assert exc.value.code == 2


@pytest.mark.parametrize(("value", "expected"), [("0.5", 0.5), ("-1.25e-2", -0.0125), (".5", 0.5)])
def test_plain_threshold_spellings_still_parse(value, expected) -> None:
    args = _parser().parse_args(_frontier_args(value))
    assert args.threshold == expected
