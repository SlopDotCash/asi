"""Shared exact validation for public evaluation measurement records."""

from __future__ import annotations

import math
from typing import cast


def real_number(name: str, value: object) -> float:
    """Return a builtin real float, finite or not, without accepting facade identities.

    Acceptance records deliberately represent non-finite observed values as
    recorded rejections (``passed=False``); only the host type is gated here.
    """

    actual_type = type(value)
    if actual_type is not int and actual_type is not float:
        raise ValueError(f"{name} must be a real number")
    try:
        return float(cast("int | float", value))
    except OverflowError as exc:
        # A huge builtin int is a real number mathematically, but it has no
        # float representation; surface the validator's ValueError contract
        # instead of leaking OverflowError to callers that only catch that.
        raise ValueError(f"{name} must be a real number") from exc


def finite_real(name: str, value: object) -> float:
    """Return a finite builtin float without accepting facade identities."""

    actual_type = type(value)
    if actual_type is not int and actual_type is not float:
        raise ValueError(f"{name} must be a finite real number")
    try:
        numeric = float(cast("int | float", value))
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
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
