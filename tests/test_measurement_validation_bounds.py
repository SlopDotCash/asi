"""Overflow and non-finite bounds in shared measurement validation."""

from __future__ import annotations

import math

import pytest

from alberta_framework.evaluation._measurement_validation import (
    finite_real,
    nonnegative_finite_real,
    real_number,
    validate_interval_bounds,
)
from alberta_framework.evaluation.continual_ia import IAAcceptanceEvidence

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("validator", [real_number, finite_real, nonnegative_finite_real])
def test_huge_integer_is_a_value_error_not_overflow(validator: object) -> None:
    with pytest.raises(ValueError, match="real number"):
        validator("value", 10**400)  # type: ignore[operator]


def test_huge_integer_acceptance_actual_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="actual"):
        IAAcceptanceEvidence(
            "check", "primary", False, 10**400, ">=", 0.0, "detail"  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("lower", "upper", "confidence"),
    [
        (math.nan, 1.0, 0.95),
        (0.0, math.nan, 0.95),
        (math.inf, math.inf, 0.95),
        (-math.inf, 0.0, 0.95),
        (0.0, math.inf, 0.95),
        (0.0, 1.0, math.nan),
        (0.0, 1.0, math.inf),
        ("0", 1.0, 0.95),
        (0.0, 1.0, True),
        (10**400, 10**401, 0.95),
        (1.0, 0.0, 0.95),
    ],
)
def test_interval_bounds_reject_nonfinite_and_untyped(
    lower: object, upper: object, confidence: object
) -> None:
    with pytest.raises(ValueError):
        validate_interval_bounds(
            lower=lower, upper=upper, confidence_level=confidence  # type: ignore[arg-type]
        )


def test_interval_bounds_accept_finite_ordered() -> None:
    validate_interval_bounds(lower=-1, upper=1, confidence_level=0.95)
    validate_interval_bounds(lower=0.5, upper=0.5, confidence_level=0.5)
    assert real_number("value", float("inf")) == math.inf
