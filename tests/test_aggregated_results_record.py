import numpy as np
import pytest

from alberta_framework.utils.experiments import AggregatedResults, MetricSummary

SUMMARY = MetricSummary(mean=2.0, std=1.0, min=1.0, max=3.0, n_seeds=3,
                        values=np.array([1.0, 2.0, 3.0]))
GOOD = dict(config_name="candidate", seeds=[0, 1, 2],
            metric_arrays={"squared_error": np.ones((3, 4))},
            summary={"squared_error": SUMMARY})


def test_a_real_aggregate_is_kept():
    aggregate = AggregatedResults(**GOOD)
    assert aggregate.seeds == [0, 1, 2]
    assert aggregate.metric_arrays["squared_error"].shape == (3, 4)


def test_an_aggregate_without_a_summary_is_kept():
    aggregate = AggregatedResults(**{**GOOD, "summary": {}})
    assert aggregate.summary == {}


@pytest.mark.parametrize(
    "change",
    [
        {"config_name": 123},
        {"seeds": [0, 0, 1]},
        {"seeds": [0, 1, True]},
        {"seeds": (0, 1, 2)},
        {"metric_arrays": {"squared_error": np.ones((5, 4))}},
        {"metric_arrays": {"squared_error": np.ones(3)}},
        {"summary": {"squared_error": SUMMARY._replace(n_seeds=2)}},
        {"summary": {"squared_error": object()}},
    ],
)
def test_an_impossible_aggregate_is_refused(change):
    with pytest.raises(ValueError):
        AggregatedResults(**{**GOOD, **change})
