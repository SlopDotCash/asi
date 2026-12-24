"""Huge-int scalars must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.micro_continual import _require_builtin_finite_real

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="must be a finite built-in real number"):
        _require_builtin_finite_real(huge, context="score")


def test_ordinary_still_accepted() -> None:
    assert _require_builtin_finite_real(3, context="score") == 3.0
    assert _require_builtin_finite_real(0.5, context="score") == 0.5
