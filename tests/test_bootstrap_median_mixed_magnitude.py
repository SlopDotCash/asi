"""Bootstrap median must not flush a tiny middle pair beside extremes."""

import math
import warnings

import numpy as np

from alberta_framework.utils.statistics import bootstrap_ci


def test_median_point_estimate_keeps_tiny_middle_pair() -> None:
    # Max-abs scaling flushed 1e-16/2e-16 to zero beside +-1e308, so the
    # point estimate came back 0.0 instead of the true median 1.5e-16.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        point, lower, upper = bootstrap_ci(
            [-1e308, 1e-16, 2e-16, 1e308],
            statistic="median",
            n_bootstrap=200,
            seed=1,
        )
    assert point == 1.5e-16
    assert math.isfinite(lower)
    assert math.isfinite(upper)
    assert lower <= upper


def test_median_of_huge_pair_stays_finite() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        point, lower, upper = bootstrap_ci(
            [1e308, 1e308], statistic="median", n_bootstrap=10, seed=1
        )
    assert (point, lower, upper) == (1e308, 1e308, 1e308)


def test_median_opposite_extremes_and_ordinary_values() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        point, _, _ = bootstrap_ci(
            [-1.7e308, 1.7e308], statistic="median", n_bootstrap=10, seed=1
        )
        ordinary, lo, hi = bootstrap_ci(
            [1.0, 2.0, 4.0], statistic="median", n_bootstrap=100, seed=3
        )
    assert point == 0.0
    assert ordinary == float(np.median([1.0, 2.0, 4.0]))
    assert lo <= ordinary <= hi
