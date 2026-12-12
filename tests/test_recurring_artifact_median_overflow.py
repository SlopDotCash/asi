"""Finite huge NMSE medians must not overflow in the recurring artifact."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.evaluation.recurring_feature_artifact import _finite_median

HUGE = 1e308


def test_median_constant_huge_is_finite() -> None:
    assert _finite_median([HUGE, HUGE]) == HUGE
    assert _finite_median([-HUGE, -HUGE]) == -HUGE
    assert _finite_median([HUGE, HUGE, HUGE, HUGE]) == HUGE


def test_median_opposite_extremes_and_odd_counts() -> None:
    assert _finite_median([-1.7e308, 1.7e308]) == 0.0
    assert _finite_median([HUGE, 1.0, HUGE]) == HUGE
    assert _finite_median([1.0, 2.0, 4.0]) == 2.0


def test_median_mixed_magnitude_middle_pair_not_flushed() -> None:
    # A global peak-derived scale would flush the small middle pair to 0.
    assert _finite_median([-HUGE, 1e-16, 2e-16, HUGE]) == 1.5e-16


def test_median_matches_numpy_for_ordinary_values() -> None:
    rng = np.random.default_rng(20261212)
    for size in range(1, 40):
        values = rng.normal(size=size) * 10.0 ** rng.integers(-6, 7)
        assert _finite_median(values.tolist()) == float(np.median(values))


def test_median_rejects_empty() -> None:
    with pytest.raises(ValueError, match="at least one"):
        _finite_median([])
