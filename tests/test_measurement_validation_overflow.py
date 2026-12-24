"""Shared measurement gates must fail closed on integers beyond float range.

``float(10**400)`` raises ``OverflowError`` rather than ``ValueError``.  The
finite gate must report such a value with its usual ``ValueError``, while the
non-finite-tolerant gate used for recorded acceptance rejections must
saturate it to signed infinity instead of crashing record construction.
"""

from __future__ import annotations

import math

import pytest

from alberta_framework.evaluation._measurement_validation import (
    finite_real,
    nonnegative_finite_real,
    real_number,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", [10**400, -(10**400)])
def test_finite_gates_reject_overflowing_integer_with_value_error(
    value: int,
) -> None:
    with pytest.raises(ValueError, match="must be a finite real number"):
        finite_real("estimate", value)
    with pytest.raises(ValueError, match="must be a finite real number"):
        nonnegative_finite_real("wall_seconds", value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(10**400, math.inf), (-(10**400), -math.inf)],
)
def test_real_number_saturates_overflowing_integer_to_signed_infinity(
    value: int, expected: float
) -> None:
    assert real_number("actual", value) == expected


def test_representable_values_are_unchanged() -> None:
    largest = int(1.7976931348623157e308)
    assert finite_real("estimate", largest) == 1.7976931348623157e308
    assert finite_real("estimate", 3) == 3.0
    assert real_number("actual", 3) == 3.0
    assert math.isnan(real_number("actual", math.nan))
