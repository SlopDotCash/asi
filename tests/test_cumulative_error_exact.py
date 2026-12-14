"""Exact prefix accumulation for cumulative error traces.

A sequential float64 cumsum rounds each running total, so a residual beside
a cancelling large prefix is lost: [1e16, 1, -1e16] accumulates to 0 instead
of 1, and unit increments after a 1e16 prefix never move the total. The
exact integer-unit accumulation used by compute_running_mean keeps those
residuals; compute_cumulative_error must do the same.
"""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.utils.metrics import compute_cumulative_error


def _history(values: list[float]) -> list[dict[str, float]]:
    return [{"squared_error": value} for value in values]


def test_cumulative_error_preserves_cancelling_residual() -> None:
    result = compute_cumulative_error(_history([1e16, 1.0, -1e16]))
    np.testing.assert_array_equal(result, [1e16, 1e16, 1.0])


def test_cumulative_error_keeps_small_increments_after_large_prefix() -> None:
    result = compute_cumulative_error(_history([1e16, 1.0, 1.0, 1.0, 1.0]))
    np.testing.assert_array_equal(
        result, [1e16, 1e16, 1e16 + 2.0, 1e16 + 4.0, 1e16 + 4.0]
    )


def test_cumulative_error_accumulates_subnormals_exactly() -> None:
    result = compute_cumulative_error(_history([5e-324, 5e-324]))
    np.testing.assert_array_equal(result, [5e-324, 1e-323])


def test_cumulative_error_refuses_unrepresentable_prefix() -> None:
    with pytest.raises(ValueError, match="cumulative error must remain finite"):
        compute_cumulative_error(_history([1e308, 1e308, -1e308]))
