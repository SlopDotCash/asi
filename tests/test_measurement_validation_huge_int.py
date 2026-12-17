"""Unrepresentable integer measurements stay inside the ValueError contract."""

from __future__ import annotations

import math

import pytest

from alberta_framework.evaluation._measurement_validation import (
    finite_real,
    nonnegative_finite_real,
    real_number,
)

pytestmark = pytest.mark.unit

_HUGE = 10**400


def test_finite_real_rejects_huge_int_with_value_error() -> None:
    with pytest.raises(ValueError, match="must be a finite real number"):
        finite_real("lower", _HUGE)
    with pytest.raises(ValueError, match="must be a finite real number"):
        finite_real("lower", -_HUGE)
    with pytest.raises(ValueError, match="must be a finite real number"):
        nonnegative_finite_real("wall_seconds", _HUGE)


def test_real_number_saturates_huge_int_to_signed_infinity() -> None:
    assert real_number("actual", _HUGE) == math.inf
    assert real_number("actual", -_HUGE) == -math.inf


def test_ordinary_values_unchanged() -> None:
    assert finite_real("estimate", 3) == 3.0
    assert finite_real("estimate", -1.5) == -1.5
    assert real_number("actual", math.inf) == math.inf
    assert nonnegative_finite_real("wall_seconds", 0) == 0.0
