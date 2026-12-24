"""Hostile-input validation for the Forager bootstrap mean interval."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.benchmarks.forager import bootstrap_mean_interval


@pytest.mark.parametrize(
    "values",
    [
        {1.0: 9, 2.0: 9},
        "12",
        [True, False],
        [10**400, 1.0],
        [[1.0], [2.0]],
        [1.0, float("nan")],
        [],
        None,
        5,
    ],
)
def test_bootstrap_rejects_hostile_values(values) -> None:
    with pytest.raises(ValueError, match="values must"):
        bootstrap_mean_interval(values)


@pytest.mark.parametrize("confidence", ["0.95", True, None, float("nan"), 0.0, 1.0])
def test_bootstrap_rejects_hostile_confidence(confidence) -> None:
    with pytest.raises(ValueError, match="confidence must"):
        bootstrap_mean_interval([1.0, 2.0], confidence=confidence)


def test_bootstrap_rejects_unbounded_resample_allocation() -> None:
    with pytest.raises(ValueError, match="resamples"):
        bootstrap_mean_interval([1.0, 2.0], resamples=10**9)


def test_bootstrap_interval_stays_finite_at_float64_extremes() -> None:
    mean, low, high = bootstrap_mean_interval([1e308, 1e308], resamples=100)
    assert mean == pytest.approx(1e308)
    assert low == pytest.approx(1e308)
    assert high == pytest.approx(1e308)


def test_bootstrap_valid_inputs_unchanged() -> None:
    mean, low, high = bootstrap_mean_interval([1.0, 2.0, 3.0], resamples=1000, seed=0)
    assert mean == pytest.approx(2.0)
    assert low <= mean <= high
    array_mean, _, _ = bootstrap_mean_interval(np.asarray([1.0, 2.0, 3.0]), resamples=10)
    assert array_mean == pytest.approx(2.0)
