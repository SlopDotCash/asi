"""Canonical-zero contracts for the shared measurement validator."""

from __future__ import annotations

import math

import pytest

from alberta_framework.evaluation._measurement_validation import (
    finite_real,
    nonnegative_finite_real,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("validator", [finite_real, nonnegative_finite_real])
def test_negative_zero_is_canonicalized(validator: object) -> None:
    result = validator("value", -0.0)  # type: ignore[operator]
    assert result == 0.0
    assert math.copysign(1.0, result) == 1.0


def test_ordinary_measurements_are_unchanged() -> None:
    assert finite_real("value", -1.5) == -1.5
    assert finite_real("value", 2) == 2.0
    assert nonnegative_finite_real("value", 0) == 0.0
    with pytest.raises(ValueError, match="non-negative"):
        nonnegative_finite_real("value", -1.5)
