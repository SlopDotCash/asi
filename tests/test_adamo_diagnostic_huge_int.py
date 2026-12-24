import pytest

from alberta_framework.benchmarks.adamo_diagnostic import _finite

HUGE = 10**400


@pytest.mark.parametrize("value", [HUGE, -HUGE])
def test_huge_int_raises_value_error(value):
    with pytest.raises(ValueError, match="must be a finite built-in number"):
        _finite(value, "metric")


def test_ordinary_int_still_accepted():
    assert _finite(2, "metric") == 2.0
