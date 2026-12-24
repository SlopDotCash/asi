"""Huge-int gradual-transition alpha must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.ipmnist_gradual import _alpha

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_alpha_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="alpha must be a finite real number"):
        _alpha(huge)


def test_ordinary_alpha_still_accepted() -> None:
    assert _alpha(0) == 0.0
    assert _alpha(1) == 1.0
    assert _alpha(0.5) == 0.5
