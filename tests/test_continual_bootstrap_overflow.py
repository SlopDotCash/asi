"""Finite float64 extremes must not overflow continual bootstrap intervals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from alberta_framework.evaluation.continual_ia import (
    paired_bootstrap_mean_interval as ia_interval,
)
from alberta_framework.evaluation.continual_multiagent import (
    paired_bootstrap_mean_interval as multiagent_interval,
)

HUGE = 1e308
INTERVALS = (ia_interval, multiagent_interval)


@pytest.mark.parametrize("interval", INTERVALS)
def test_bootstrap_constant_huge(interval: object) -> None:
    result = interval(  # type: ignore[operator]
        np.array([HUGE, HUGE]), confidence_level=0.95, resamples=100, seed=0
    )
    assert result.estimate == HUGE
    assert result.lower == HUGE
    assert result.upper == HUGE


@pytest.mark.parametrize("interval", INTERVALS)
def test_bootstrap_opposite_extremes_finite(interval: object) -> None:
    result = interval(  # type: ignore[operator]
        np.array([-1.7e308, 1.7e308]),
        confidence_level=0.95,
        resamples=100,
        seed=0,
    )
    assert result.estimate == 0.0
    assert math.isfinite(result.lower)
    assert math.isfinite(result.upper)
    assert result.lower <= 0.0 <= result.upper


@pytest.mark.parametrize("interval", INTERVALS)
def test_bootstrap_ordinary_and_subnormal_unchanged(interval: object) -> None:
    ordinary = interval(  # type: ignore[operator]
        np.array([1.0, 2.0, 4.0]), confidence_level=0.95, resamples=100, seed=0
    )
    assert ordinary.estimate == 7.0 / 3.0
    assert ordinary.lower <= ordinary.estimate <= ordinary.upper
    subnormal = interval(  # type: ignore[operator]
        np.array([5e-324, 5e-324]), confidence_level=0.95, resamples=10, seed=0
    )
    assert subnormal.estimate == 5e-324
    assert subnormal.lower == subnormal.upper == 5e-324
