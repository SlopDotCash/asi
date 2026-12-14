"""Confidence levels are host doubles, not float32-consumed scalars.

A level strictly inside (0, 1) in float64 must be accepted even when it
would narrow to a float32 endpoint (0 or 1); only the exact endpoints
and values outside the interval are invalid.
"""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.utils.statistics import (
    bootstrap_ci,
    compute_statistics,
    compute_timeseries_statistics,
)


@pytest.mark.parametrize("confidence_level", [1e-50, 0.9999999999])
def test_compute_statistics_accepts_float64_confidence_levels(
    confidence_level: float,
) -> None:
    summary = compute_statistics([1.0, 2.0, 3.0], confidence_level=confidence_level)
    assert summary.ci_lower <= summary.mean <= summary.ci_upper


def test_compute_timeseries_accepts_float64_confidence_level() -> None:
    mean, ci_lower, ci_upper = compute_timeseries_statistics(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        confidence_level=0.9999999999,
    )
    assert np.all(ci_lower <= mean)
    assert np.all(mean <= ci_upper)


def test_bootstrap_ci_accepts_float64_confidence_level() -> None:
    point, ci_lower, ci_upper = bootstrap_ci(
        [1.0, 2.0, 3.0],
        confidence_level=1e-50,
        n_bootstrap=10,
    )
    assert point == 2.0
    assert 1.0 <= ci_lower <= ci_upper <= 3.0


@pytest.mark.parametrize("confidence_level", [0.0, 1.0, -0.1, 1.1])
def test_confidence_level_endpoints_still_rejected(confidence_level: float) -> None:
    with pytest.raises(ValueError, match="confidence_level"):
        compute_statistics([1.0, 2.0], confidence_level=confidence_level)
