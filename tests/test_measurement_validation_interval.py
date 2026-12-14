"""Interval-bounds validation must refuse non-finite bounds.

``validate_interval_bounds`` is the shared exact validator for
public evaluation measurement records, but it compared its
inputs directly: a NaN bound makes ``lower > upper`` vacuously
false, so NaN/infinite intervals passed as ordered, and a bool
or str bound aliased a float or faulted with ``TypeError``.
"""

import math

import pytest

from alberta_framework.evaluation._measurement_validation import (
    validate_interval_bounds,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "lower,upper",
    [
        (math.nan, 1.0),
        (0.0, math.nan),
        (math.inf, math.inf),
        (-math.inf, 1.0),
        (0.0, math.inf),
    ],
)
def test_nonfinite_bounds_refuse(lower, upper):
    with pytest.raises(ValueError, match="finite real number"):
        validate_interval_bounds(
            lower=lower, upper=upper, confidence_level=0.95
        )


@pytest.mark.parametrize("bad", [True, "0", None])
def test_facade_bound_types_refuse(bad):
    with pytest.raises(ValueError, match="finite real number"):
        validate_interval_bounds(
            lower=bad, upper=1.0, confidence_level=0.95
        )
    with pytest.raises(ValueError, match="finite real number"):
        validate_interval_bounds(
            lower=0.0, upper=bad, confidence_level=0.95
        )
    with pytest.raises(ValueError, match="finite real number"):
        validate_interval_bounds(
            lower=0.0, upper=1.0, confidence_level=bad
        )


@pytest.mark.parametrize(
    "lower,upper,confidence_level",
    [
        (10**400, 10**401, 0.95),
        (0.0, 10**400, 0.95),
        (0.0, 1.0, 10**400),
    ],
)
def test_unrepresentable_int_bounds_refuse_as_value_error(
    lower, upper, confidence_level
):
    # An int too large for float64 must refuse with the module's
    # documented ValueError, not leak OverflowError from float().
    with pytest.raises(ValueError, match="finite real number"):
        validate_interval_bounds(
            lower=lower, upper=upper, confidence_level=confidence_level
        )


def test_ordering_and_domain_contracts_preserved():
    validate_interval_bounds(lower=0.0, upper=1.0, confidence_level=0.95)
    validate_interval_bounds(lower=1, upper=1, confidence_level=0.5)
    with pytest.raises(ValueError, match="lower must not exceed upper"):
        validate_interval_bounds(lower=2.0, upper=1.0, confidence_level=0.95)
    with pytest.raises(ValueError, match=r"confidence_level must lie in \(0, 1\)"):
        validate_interval_bounds(lower=0.0, upper=1.0, confidence_level=1.0)
