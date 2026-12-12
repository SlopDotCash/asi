"""Finite float64 extremes must not overflow artifact bootstrap/median."""

from __future__ import annotations

import math

from alberta_framework.evaluation.recurring_feature_artifact import (
    paired_bootstrap_mean_interval as recurring_interval,
)
from alberta_framework.evaluation.scale_robust_feature_artifact import (
    _median,
    paired_bootstrap_mean_interval as scale_robust_interval,
)

HUGE = 1e308


def test_recurring_bootstrap_constant_huge() -> None:
    result = recurring_interval([HUGE, HUGE], seed_offset=0)
    assert result["estimate"] == HUGE
    assert result["lower"] == HUGE
    assert result["upper"] == HUGE


def test_scale_robust_bootstrap_constant_huge() -> None:
    result = scale_robust_interval([HUGE, HUGE])
    assert result["estimate"] == HUGE
    assert result["lower"] == HUGE
    assert result["upper"] == HUGE


def test_bootstrap_opposite_extremes_finite() -> None:
    for result in (
        recurring_interval([-1.7e308, 1.7e308], seed_offset=0),
        scale_robust_interval([-1.7e308, 1.7e308]),
    ):
        assert result["estimate"] == 0.0
        assert math.isfinite(float(result["lower"]))
        assert math.isfinite(float(result["upper"]))
        assert float(result["lower"]) <= 0.0 <= float(result["upper"])


def test_median_constant_huge() -> None:
    assert _median([HUGE, HUGE]) == HUGE
    assert _median([-1.7e308, 1.7e308]) == 0.0
    assert _median([1.0, 2.0, 4.0]) == 2.0


def test_median_mixed_magnitude_not_flushed() -> None:
    # A global peak-derived scale flushed the small middle pair to zero.
    assert _median([-HUGE, 1e-16, 2e-16, HUGE]) == 1.5e-16


def test_bootstrap_mixed_magnitude_tiny_resamples_not_flushed() -> None:
    for result in (
        recurring_interval([-HUGE, 1e-16, 2e-16, HUGE], seed_offset=0),
        scale_robust_interval([-HUGE, 1e-16, 2e-16, HUGE]),
    ):
        # True mean is 7.5e-17; tiny-only resamples keep the lower bound
        # at the small scale instead of collapsing the interval to the
        # huge scale or flushing the estimate to zero.
        assert result["estimate"] == 7.5e-17
        assert math.isfinite(float(result["lower"]))
        assert math.isfinite(float(result["upper"]))
        assert float(result["lower"]) <= 7.5e-17 <= float(result["upper"])
