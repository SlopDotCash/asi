"""Huge-int scalars must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.reference_life import _require_finite_real

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="must be a finite real number"):
        _require_finite_real("reward", huge)


def test_ordinary_still_accepted() -> None:
    assert _require_finite_real("reward", 3) == 3.0
    assert _require_finite_real("reward", 0.5) == 0.5
