"""Significance tables must not round a p-value to 0.0000 or 1.0000."""

from alberta_framework.utils.export import generate_significance_table
from alberta_framework.utils.statistics import SignificanceResult


def _table(p_value: float, significant: bool, fmt: str) -> str:
    results = {
        ("candidate", "control"): SignificanceResult(
            test_name="paired_t_test",
            statistic=4.0,
            p_value=p_value,
            significant=significant,
            alpha=0.05,
            effect_size=0.5,
            method_a="candidate",
            method_b="control",
        )
    }
    return generate_significance_table(results, format=fmt)


def test_tiny_p_value_is_not_rendered_as_zero() -> None:
    assert "$<$0.0001" in _table(0.00004, True, "latex")
    assert "<0.0001" in _table(0.00004, True, "markdown")
    assert "0.0000" not in _table(0.00004, True, "markdown")


def test_near_one_p_value_is_not_rendered_as_one() -> None:
    assert "$>$0.9999" in _table(0.99996, False, "latex")
    assert ">0.9999" in _table(0.99996, False, "markdown")
    assert "1.0000" not in _table(0.99996, False, "markdown")


def test_ordinary_p_value_keeps_four_decimals() -> None:
    assert "0.0100" in _table(0.01, True, "latex")
    assert "0.5000" in _table(0.5, False, "markdown")
