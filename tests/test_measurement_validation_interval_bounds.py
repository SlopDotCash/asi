"""Interval bounds must be finite before their ordering is trusted."""

from __future__ import annotations

import math

import pytest

from alberta_framework.evaluation._measurement_validation import (
    validate_interval_bounds,
)


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        (math.nan, 1.0),
        (0.0, math.nan),
        (math.nan, math.nan),
        (-math.inf, 1.0),
        (0.0, math.inf),
        (-math.inf, math.inf),
    ],
)
def test_nonfinite_interval_bounds_are_rejected(
    lower: float, upper: float
) -> None:
    with pytest.raises(ValueError, match="interval bounds must be finite"):
        validate_interval_bounds(
            lower=lower, upper=upper, confidence_level=0.95
        )


def test_finite_interval_bounds_still_validate() -> None:
    validate_interval_bounds(lower=-1.0, upper=1.0, confidence_level=0.95)
    validate_interval_bounds(lower=0.5, upper=0.5, confidence_level=0.5)
    with pytest.raises(ValueError, match="lower must not exceed upper"):
        validate_interval_bounds(lower=2.0, upper=1.0, confidence_level=0.95)
