"""Unrelated outliers must not erase finite central order statistics."""

import statistics
import warnings

import numpy as np
import pytest

from alberta_framework.utils.statistics import (
    compute_statistics,
    compute_timeseries_statistics,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_summary_preserves_tiny_median_beside_large_outlier(sign: float) -> None:
    values = [sign * 1e-200, sign * 1e-200, sign * 1e308]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        summary = compute_statistics(values)
    assert summary.median == statistics.median(values)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_summary_preserves_tiny_interquartile_range(sign: float) -> None:
    values = np.concatenate((np.linspace(1e-200, 9e-200, 99), [1e308])) * sign
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        summary = compute_statistics(values)
    assert summary.median != 0.0
    assert summary.median == pytest.approx(median, rel=1e-14, abs=0.0)
    assert summary.iqr > 0.0
    assert summary.iqr == pytest.approx(q75 - q25, rel=1e-14, abs=0.0)


def test_summary_large_constant_quantiles_stay_finite() -> None:
    maximum = np.finfo(np.float64).max
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        summary = compute_statistics([maximum] * 4)
    assert summary.median == maximum
    assert summary.iqr == 0.0


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_summary_std_keeps_clustered_spread_precision(sign: float) -> None:
    import math

    upper = sign * 1e300
    lower = math.nextafter(upper, 0.0)
    values = [upper, lower]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        summary = compute_statistics(values)
    # One-ulp spread: sample std is |upper - lower| / sqrt(2). Max-abs
    # normalization alone reported this roughly 25% too small.
    expected = abs(upper - lower) / math.sqrt(2.0)
    assert summary.std == pytest.approx(expected, rel=1e-12, abs=0.0)
    assert summary.sem == pytest.approx(expected / math.sqrt(2.0), rel=1e-12, abs=0.0)


def test_timeseries_ci_keeps_clustered_spread_precision() -> None:
    import math

    from scipy import stats

    upper = 1e300
    lower = math.nextafter(upper, 0.0)
    mean, ci_lower, ci_upper = compute_timeseries_statistics(
        np.array([[upper], [lower]])
    )
    sem = abs(upper - lower) / 2.0
    margin = float(stats.t.ppf(0.975, 1)) * sem
    assert mean[0] == pytest.approx((upper + lower) / 2.0, rel=1e-15, abs=0.0)
    assert ci_upper[0] - ci_lower[0] == pytest.approx(
        2.0 * margin, rel=0.1, abs=0.0  # bounds quantize to the 1e300 ulp grid
    )
