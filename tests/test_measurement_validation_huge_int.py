"""Huge-int scalars must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation._measurement_validation import finite_real, real_number

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="must be a real number"):
        real_number("score", huge)
    with pytest.raises(ValueError, match="must be a finite real number"):
        finite_real("score", huge)


def test_ordinary_still_accepted() -> None:
    assert real_number("score", 3) == 3.0
    assert finite_real("score", 0.5) == 0.5
