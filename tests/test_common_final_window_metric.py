import pytest

from alberta_framework.utils.statistics import common_final_window


def test_non_string_metric_is_refused_even_when_windows_agree():
    with pytest.raises(ValueError, match="metric"):
        common_final_window({"a": 10, "b": 10}, 5, 123)  # type: ignore[arg-type]


def test_string_metric_still_returns_the_common_window():
    assert common_final_window({"a": 10, "b": 10}, 5, "squared_error") == 5
