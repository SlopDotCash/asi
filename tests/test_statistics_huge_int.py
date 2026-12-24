"""Huge-int fail-closed gates for public significance result records.

``_require_result_probability`` and ``_require_extended_statistic`` accept
exact ``int`` scalars for ``SignificanceResult`` fields; an int beyond the
float64 range used to leak ``OverflowError`` from ``float(value)`` past the
gates' documented ``ValueError`` refusals. The sibling ``_require_probability``
in the same module already normalizes conversion failures to ``ValueError``.
"""

from __future__ import annotations

import pytest

from alberta_framework.utils.statistics import (
    SignificanceResult,
    _require_extended_statistic,
    _require_result_probability,
)

pytestmark = pytest.mark.unit

_HUGE = 10**400


def _legal_result(**overrides: object) -> SignificanceResult:
    payload: dict[str, object] = {
        "test_name": "probe",
        "statistic": 1.5,
        "p_value": 0.01,
        "significant": True,
        "alpha": 0.05,
        "effect_size": 0.5,
        "method_a": "a",
        "method_b": "b",
    }
    payload.update(overrides)
    return SignificanceResult(**payload)  # type: ignore[arg-type]


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_result_probability_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="p_value must be a builtin probability"):
        _require_result_probability("p_value", huge, strict=False)


def test_result_probability_keeps_ordinary_numbers() -> None:
    assert _require_result_probability("p_value", 0, strict=False) == 0.0
    assert _require_result_probability("p_value", 1, strict=False) == 1.0
    assert _require_result_probability("alpha", 0.05, strict=True) == 0.05


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_extended_statistic_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="statistic must be a builtin extended-real number"):
        _require_extended_statistic("statistic", huge)


def test_extended_statistic_keeps_ordinary_numbers() -> None:
    assert _require_extended_statistic("statistic", 3) == 3.0
    assert _require_extended_statistic("statistic", float("inf")) == float("inf")
    with pytest.raises(ValueError, match="statistic must not be NaN"):
        _require_extended_statistic("statistic", float("nan"))


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_significance_result_refuses_huge_int_fields(huge: int) -> None:
    with pytest.raises(ValueError, match="p_value must be a builtin probability"):
        _legal_result(p_value=huge)
    with pytest.raises(ValueError, match="statistic must be a builtin extended-real number"):
        _legal_result(statistic=huge)
    with pytest.raises(ValueError, match="effect_size must be a builtin extended-real number"):
        _legal_result(effect_size=huge)


def test_significance_result_keeps_ordinary_int_fields() -> None:
    legal = _legal_result(statistic=2, effect_size=1)
    assert legal.statistic == 2.0
    assert legal.effect_size == 1.0
