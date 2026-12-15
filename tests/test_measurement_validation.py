"""Shared evaluation measurement validator contracts."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation._measurement_validation import (
    finite_real,
    nonnegative_finite_real,
    real_number,
)


def test_huge_int_is_value_error_not_overflow_error() -> None:
    huge = 10**400
    with pytest.raises(ValueError, match="real number"):
        real_number("value", huge)
    with pytest.raises(ValueError, match="finite real number"):
        finite_real("value", huge)
    with pytest.raises(ValueError, match="finite real number"):
        nonnegative_finite_real("value", -huge)


def test_ordinary_and_nonfinite_values_keep_their_contract() -> None:
    assert real_number("value", 3) == 3.0
    assert real_number("value", float("inf")) == float("inf")
    assert finite_real("value", -1.5) == -1.5
    with pytest.raises(ValueError, match="finite real number"):
        finite_real("value", float("nan"))
