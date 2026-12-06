"""Exact-prefix regression tests for compute_cumulative_error."""

from __future__ import annotations

import pytest

from alberta_framework.utils.metrics import compute_cumulative_error

pytestmark = pytest.mark.unit


def test_cumulative_error_preserves_small_increments_beside_large_total() -> None:
    history = [
        {"squared_error": 1e16},
        {"squared_error": 1.0},
        {"squared_error": 1.0},
    ]
    assert compute_cumulative_error(history).tolist() == [1e16, 1e16, 1e16 + 2]


def test_cumulative_error_ordinary_values_unchanged() -> None:
    history = [
        {"squared_error": 0.5},
        {"squared_error": 0.25},
        {"squared_error": 0.125},
    ]
    assert compute_cumulative_error(history).tolist() == [0.5, 0.75, 0.875]


def test_cumulative_error_unrepresentable_prefix_still_rejected() -> None:
    history = [{"squared_error": 1e308}, {"squared_error": 1e308}]
    with pytest.raises(ValueError, match="cumulative error must remain finite"):
        compute_cumulative_error(history)
