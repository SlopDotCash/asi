"""Shared exact validation for public evaluation measurement records."""

from __future__ import annotations

import math
from typing import cast


def _builtin_float(value: int | float) -> float:
    """Convert an exact builtin int/float, saturating unrepresentable ints.

    ``float(10**400)`` raises ``OverflowError`` even though the value passed
    the exact-type gate.  An integer beyond the float64 range is, for every
    consumer of this module, indistinguishable from the signed infinity it
    saturates to: ``real_number`` records it as a non-finite rejection and
    ``finite_real`` refuses it with ``ValueError`` like any other non-finite
    measurement, instead of leaking a bare ``OverflowError`` past callers
    that only handle the documented ``ValueError`` contract.
    """

    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def real_number(name: str, value: object) -> float:
    """Return a builtin real float, finite or not, without accepting facade identities.

    Acceptance records deliberately represent non-finite observed values as
    recorded rejections (``passed=False``); only the host type is gated here.
    """

    actual_type = type(value)
    if actual_type is not int and actual_type is not float:
        raise ValueError(f"{name} must be a real number")
    return _builtin_float(cast("int | float", value))


def finite_real(name: str, value: object) -> float:
    """Return a finite builtin float without accepting facade identities."""

    actual_type = type(value)
    if actual_type is not int and actual_type is not float:
        raise ValueError(f"{name} must be a finite real number")
    numeric = _builtin_float(cast("int | float", value))
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite real number")
    return numeric


def nonnegative_finite_real(name: str, value: object) -> float:
    """Return one finite, non-negative measurement."""

    numeric = finite_real(name, value)
    if numeric < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return numeric


def validate_interval_bounds(
    *, lower: float, upper: float, confidence_level: float
) -> None:
    """Validate ordering and the open-unit confidence domain."""

    if lower > upper:
        raise ValueError("lower must not exceed upper")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")


__all__ = ["finite_real", "nonnegative_finite_real", "validate_interval_bounds"]
