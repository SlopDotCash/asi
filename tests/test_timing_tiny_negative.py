"""Strictly negative durations narrower than float are refused, not rendered."""

from __future__ import annotations

from fractions import Fraction

import pytest

from alberta_framework.utils.timing import format_duration

pytestmark = pytest.mark.unit


def test_format_duration_rejects_tiny_negative_fraction() -> None:
    # float(Fraction(-1, 10**400)) is -0.0, so a float-only sign check
    # missed it and it rendered "-0.00s" instead of raising like -0.001.
    with pytest.raises(ValueError, match="finite real number"):
        format_duration(Fraction(-1, 10**400))


def test_format_duration_accepts_tiny_positive_fraction() -> None:
    assert format_duration(Fraction(1, 10**400)) == "0.00s"


def test_format_duration_still_rejects_plain_negative() -> None:
    with pytest.raises(ValueError, match="finite real number"):
        format_duration(-0.001)
