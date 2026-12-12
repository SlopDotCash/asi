"""Bootstrap percentile interpolation must not overflow between extremes."""

import math
import warnings

import numpy as np

from alberta_framework.utils.statistics import bootstrap_ci


def test_bootstrap_mean_ci_between_opposite_float64_extremes_is_finite() -> None:
    extreme = float(np.finfo(np.float64).max)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        point, lower, upper = bootstrap_ci(
            [-extreme, extreme], statistic="mean", n_bootstrap=2, seed=10
        )
    assert point == 0.0
    assert math.isfinite(lower)
    assert math.isfinite(upper)
    assert lower <= point <= upper
    # The two replicates are -extreme and +extreme, so the 2.5%/97.5%
    # linear percentiles sit 2.5% in from each end.
    assert lower == -0.95 * extreme
    assert upper == 0.95 * extreme
