"""Blank/control identity gates for publication significance records."""

from __future__ import annotations

import pytest

from alberta_framework.utils.statistics import SignificanceResult


def _result(**overrides: object) -> SignificanceResult:
    fields: dict[str, object] = {
        "test_name": "paired t-test",
        "statistic": 1.0,
        "p_value": 0.01,
        "significant": True,
        "alpha": 0.05,
        "effect_size": 0.2,
        "method_a": "candidate",
        "method_b": "baseline",
    }
    fields.update(overrides)
    return SignificanceResult(**fields)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["test_name", "method_a", "method_b"])
@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        "\t",
        " \u00a0 ",
        "a\nb",
        "a\x00b",
        "a\x7fb",
        "a\u0085b",
        "a\u2028b",
        "a\u2029b",
        "\u200b",
        "a\u200bb",
    ],
)
def test_significance_result_refuses_blank_or_control_names(
    field: str, value: str
) -> None:
    """A whitespace-only or control-bearing name is not an identity."""

    with pytest.raises(ValueError, match=field):
        _result(**{field: value})


def test_significance_result_keeps_ordinary_names() -> None:
    """Names with ordinary internal spaces remain accepted unchanged."""

    result = _result(method_a="candidate v2", method_b="baseline v1")
    assert result.method_a == "candidate v2"
    assert result.method_b == "baseline v1"
    with pytest.raises(ValueError, match="method_b"):
        result._replace(method_b="  ")
