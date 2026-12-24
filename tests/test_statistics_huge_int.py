"""Huge-int statistic scalars must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.utils.statistics import (
    _require_extended_statistic,
    _require_result_probability,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_probability_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="must be a builtin probability"):
        _require_result_probability("p", huge, strict=False)


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_extended_statistic_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="must be a builtin extended-real number"):
        _require_extended_statistic("s", huge)


def test_ordinary_scalars_still_accepted() -> None:
    assert _require_result_probability("p", 1, strict=False) == 1.0
    assert _require_extended_statistic("s", 3) == 3.0
    assert _require_extended_statistic("s", float("inf")) == float("inf")
