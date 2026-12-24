"""Forager reward-trace decays must name distinct float32 traces."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager import ForagerFeatureConfig


@pytest.mark.parametrize(
    "decays",
    [
        (0.9, 0.9),
        (-0.0, 0.0),
        (0, 0.0),
        (0.5, 0.5 + 2.0**-26),
    ],
)
def test_duplicate_reward_trace_decays_are_refused(
    decays: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError, match="unique in float32"):
        ForagerFeatureConfig(reward_trace_decays=decays)


def test_distinct_reward_trace_decays_are_accepted() -> None:
    config = ForagerFeatureConfig(reward_trace_decays=(0.9, 0.99, 0.999))
    assert config.reward_trace_decays == (0.9, 0.99, 0.999)
