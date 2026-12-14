"""Hostile identity gate for paired bootstrap differences in two artifacts."""

from __future__ import annotations

from decimal import Decimal

import pytest

from alberta_framework.evaluation.recurring_feature_artifact import (
    paired_bootstrap_mean_interval as recurring_interval,
)
from alberta_framework.evaluation.scale_robust_feature_artifact import (
    paired_bootstrap_mean_interval as scale_interval,
)

pytestmark = pytest.mark.unit


class _HostileFloat(float):
    def __float__(self) -> float:  # type: ignore[override]
        raise AssertionError("hostile float must not run")


class _HostileList(list):  # type: ignore[type-arg]
    def __iter__(self):  # type: ignore[override]
        raise AssertionError("hostile iter must not run")


BAD_DIFFERENCES = [
    "12",
    {1.0: "a", 2.0: "b"},
    _HostileList([1.0, 2.0]),
    [True, False],
    ["1.5", "2.5"],
    [Decimal("1.5"), Decimal("2.5")],
    [_HostileFloat(1.0), 2.0],
    [None, 2.0],
    [[1.0], [2.0]],
]


@pytest.mark.parametrize("differences", BAD_DIFFERENCES)
def test_recurring_rejects_non_exact_differences(differences: object) -> None:
    with pytest.raises(TypeError, match="exact list or tuple of exact numbers"):
        recurring_interval(differences, seed_offset=0)  # type: ignore[arg-type]


@pytest.mark.parametrize("differences", BAD_DIFFERENCES)
def test_scale_rejects_non_exact_differences(differences: object) -> None:
    with pytest.raises(TypeError, match="exact list or tuple of exact numbers"):
        scale_interval(differences)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed_offset", [True, 1.0, "1", None])
def test_recurring_rejects_non_exact_seed_offset(seed_offset: object) -> None:
    with pytest.raises(TypeError, match="seed_offset must be an exact integer"):
        recurring_interval([1.0, 2.0], seed_offset=seed_offset)  # type: ignore[arg-type]


def test_huge_int_difference_is_finite_value_error() -> None:
    with pytest.raises(ValueError, match="must be finite"):
        recurring_interval([10**400, 1.0], seed_offset=0)
    with pytest.raises(ValueError, match="must all be finite"):
        scale_interval([10**400, 1.0])


def test_exact_differences_still_accepted() -> None:
    for interval in (
        recurring_interval([1, 2.0], seed_offset=0),
        recurring_interval((1.0, 2.0), seed_offset=1),
        scale_interval([1, 2.0]),
        scale_interval((1.0, 2.0)),
    ):
        assert interval["estimate"] == 1.5
        assert interval["sample_size"] == 2
