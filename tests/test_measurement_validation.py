from __future__ import annotations

import pytest

from alberta_framework.evaluation._measurement_validation import (
    finite_real,
    nonnegative_finite_real,
    real_number,
)


def test_huge_exact_int_is_a_value_error_not_overflow() -> None:
    huge = 10**400
    with pytest.raises(ValueError, match="must be a finite real number"):
        finite_real("estimate", huge)
    with pytest.raises(ValueError, match="must be a finite real number"):
        nonnegative_finite_real("wall_seconds", huge)
    with pytest.raises(ValueError, match="must be a real number"):
        real_number("actual", huge)
    with pytest.raises(ValueError, match="must be a real number"):
        real_number("actual", -huge)


def test_representable_values_still_pass() -> None:
    assert finite_real("estimate", 3) == 3.0
    assert nonnegative_finite_real("wall_seconds", 0) == 0.0
    assert real_number("actual", float("inf")) == float("inf")
