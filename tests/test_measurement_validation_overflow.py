"""Overflow-boundary checks for shared measurement validation."""

from __future__ import annotations

import math

import pytest

from alberta_framework.evaluation._measurement_validation import (
    finite_real,
    nonnegative_finite_real,
    real_number,
)


def test_real_number_saturates_huge_ints_to_signed_infinity() -> None:
    # Acceptance records represent non-finite observed values as
    # recorded rejections; an exact int past the binary64 range must
    # reach that path as signed infinity, not crash the conversion.
    assert real_number("value", 10**400) == math.inf
    assert real_number("value", -(10**400)) == -math.inf
    assert real_number("value", 3) == 3.0
    assert real_number("value", math.inf) == math.inf


def test_finite_real_refuses_huge_ints_as_value_error() -> None:
    for value in (10**400, -(10**400)):
        with pytest.raises(ValueError, match="finite real number"):
            finite_real("value", value)
        with pytest.raises(ValueError, match="finite real number"):
            nonnegative_finite_real("value", value)
    assert finite_real("value", 3) == 3.0
    assert nonnegative_finite_real("value", 0) == 0.0
