import math

import pytest

from alberta_framework.utils.statistics import StatisticalSummary

GOOD = dict(mean=1.0, std=0.5, sem=0.25, ci_lower=0.5, ci_upper=1.5,
            median=1.0, iqr=0.5, n_seeds=4)


def test_a_real_summary_is_kept():
    summary = StatisticalSummary(**GOOD)
    assert summary.mean == 1.0
    assert summary.n_seeds == 4


@pytest.mark.parametrize(
    "change",
    [
        {"std": -0.5},
        {"sem": -0.25},
        {"iqr": -0.5},
        {"ci_lower": 2.0},
        {"mean": math.nan},
        {"median": math.inf},
        {"n_seeds": 0},
        {"n_seeds": True},
    ],
)
def test_an_impossible_summary_is_refused(change):
    with pytest.raises(ValueError):
        StatisticalSummary(**{**GOOD, **change})
