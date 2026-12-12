"""Bootstrap mean intervals must stay finite for finite extreme inputs.

``np.mean([1e308, 1e308])`` overflows to ``inf`` even though the mean and
every resampled mean are representable, so the interval builders rescale by
an exact power of two before averaging.
"""

from __future__ import annotations

import math

import numpy as np

from alberta_framework.benchmarks.forager import bootstrap_mean_interval
from alberta_framework.evaluation.continual_ia import (
    paired_bootstrap_mean_interval as ia_interval,
)
from alberta_framework.evaluation.continual_multiagent import (
    paired_bootstrap_mean_interval as multiagent_interval,
)

HUGE = 1e308


def test_paired_bootstrap_constant_huge_values_stay_finite() -> None:
    values = np.asarray([HUGE, HUGE], dtype=np.float64)
    for interval in (
        ia_interval(values, confidence_level=0.95, resamples=100, seed=0),
        multiagent_interval(values, confidence_level=0.95, resamples=100, seed=0),
    ):
        assert interval.estimate == HUGE
        assert interval.lower == HUGE
        assert interval.upper == HUGE


def test_paired_bootstrap_opposite_extremes_stay_finite() -> None:
    values = np.asarray([-1.7e308, 1.7e308], dtype=np.float64)
    for interval in (
        ia_interval(values, confidence_level=0.95, resamples=100, seed=0),
        multiagent_interval(values, confidence_level=0.95, resamples=100, seed=0),
    ):
        assert interval.estimate == 0.0
        assert math.isfinite(interval.lower)
        assert math.isfinite(interval.upper)
        assert -1.7e308 <= interval.lower <= interval.upper <= 1.7e308


def test_forager_bootstrap_constant_huge_values_stay_finite() -> None:
    mean, low, high = bootstrap_mean_interval(
        [HUGE, HUGE], confidence=0.95, resamples=100, seed=0
    )
    assert (mean, low, high) == (HUGE, HUGE, HUGE)


def test_ordinary_scale_results_are_unchanged() -> None:
    values = np.asarray([1.0, 2.0, 4.0], dtype=np.float64)
    interval = multiagent_interval(
        values, confidence_level=0.95, resamples=100, seed=0
    )
    assert interval.estimate == float(np.mean(values))
    mean, low, high = bootstrap_mean_interval(
        [1.0, 2.0, 4.0], confidence=0.95, resamples=100, seed=0
    )
    assert mean == float(np.mean(values))
    assert low <= mean <= high
