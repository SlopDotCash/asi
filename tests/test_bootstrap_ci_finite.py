"""bootstrap_ci must return a finite, ordered interval for extreme samples."""

import warnings

import numpy as np
import pytest

from alberta_framework.utils.statistics import _percentile_linear, bootstrap_ci


def test_two_replicate_opposite_extremes_stay_finite() -> None:
    # seed=10 draws resample means [-1.7e308, 1.7e308]; np.percentile's
    # interpolation subtracts them (overflow), so the interval came back
    # [inf, -inf] -- non-finite and inverted -- instead of finite bounds
    # between the two statistics.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        point, lower, upper = bootstrap_ci(
            [1.7e308, -1.7e308], n_bootstrap=2, seed=10
        )
    assert point == 0.0
    assert lower == pytest.approx(-1.615e308)
    assert upper == pytest.approx(1.615e308)
    assert lower <= point <= upper


def test_median_opposite_extremes_stay_finite() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        point, lower, upper = bootstrap_ci(
            [-1.7e308, 1.7e308], statistic="median", n_bootstrap=2, seed=10
        )
    assert np.isfinite([point, lower, upper]).all()
    assert lower <= point <= upper


def test_single_value_interval_is_the_value() -> None:
    assert bootstrap_ci([5.0], n_bootstrap=4, seed=0) == (5.0, 5.0, 5.0)


@pytest.mark.parametrize("percent", [0.0, 2.5, 25.0, 50.0, 97.5, 100.0])
def test_percentile_linear_matches_numpy_on_ordinary_values(
    percent: float,
) -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        values = rng.normal(0.0, 1.0, size=int(rng.integers(1, 60)))
        assert _percentile_linear(values, percent) == pytest.approx(
            float(np.percentile(values, percent))
        )
