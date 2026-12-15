import numpy as np
import pytest

from alberta_framework.utils.experiments import MetricSummary

GOOD = dict(mean=2.0, std=1.0, min=1.0, max=3.0, n_seeds=3,
            values=np.array([1.0, 2.0, 3.0]))


def test_a_real_summary_is_kept():
    summary = MetricSummary(**GOOD)
    assert summary.n_seeds == 3
    assert summary.values.tolist() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    "change",
    [
        {"std": -1.0},
        {"min": 4.0},
        {"mean": float("nan")},
        {"n_seeds": 2},
        {"n_seeds": True},
        {"values": np.array([1.0, float("inf"), 3.0])},
        {"values": np.array([[1.0, 2.0, 3.0]])},
    ],
)
def test_an_impossible_summary_is_refused(change):
    with pytest.raises(ValueError):
        MetricSummary(**{**GOOD, **change})
