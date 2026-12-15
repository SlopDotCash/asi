import pytest

from alberta_framework.utils.experiments import _require_metrics_history

HUGE = 10**400


@pytest.mark.parametrize("value", [HUGE, -HUGE])
def test_huge_int_metric_raises_value_error(value):
    with pytest.raises(ValueError, match="contains non-finite samples"):
        _require_metrics_history([{"accuracy": value}])


def test_huge_int_metric_in_later_step_raises_value_error():
    with pytest.raises(ValueError, match="contains non-finite samples"):
        _require_metrics_history([{"accuracy": 0.5}, {"accuracy": HUGE}])


def test_ordinary_int_metric_still_accepted():
    assert _require_metrics_history([{"accuracy": 1}]) == [{"accuracy": 1.0}]
