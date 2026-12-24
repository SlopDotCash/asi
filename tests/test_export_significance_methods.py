"""Significance tables must not claim comparisons that are not in the results."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.utils.experiments import AggregatedResults, MetricSummary
from alberta_framework.utils.export import (
    generate_latex_table,
    generate_markdown_table,
    generate_significance_table,
)
from alberta_framework.utils.statistics import SignificanceResult

pytestmark = pytest.mark.unit


def _result(name: str, value: float) -> AggregatedResults:
    values = np.full(2, value, dtype=np.float64)
    return AggregatedResults(
        config_name=name,
        seeds=[0, 1],
        metric_arrays={"squared_error": np.full((2, 5), value, dtype=np.float64)},
        summary={
            "squared_error": MetricSummary(
                mean=value,
                std=0.0,
                min=value,
                max=value,
                n_seeds=2,
                values=values,
            )
        },
    )


def _significance(method_a: str, method_b: str) -> SignificanceResult:
    return SignificanceResult(
        test_name="t",
        statistic=5.0,
        p_value=0.001,
        significant=True,
        alpha=0.05,
        effect_size=1.0,
        method_a=method_a,
        method_b=method_b,
    )


def test_tables_reject_significance_for_unknown_methods() -> None:
    results = {"a": _result("a", 1.0), "b": _result("b", 2.0)}
    unknown = {("a", "typo"): _significance("a", "typo")}
    with pytest.raises(ValueError, match="not in results"):
        generate_latex_table(results, significance_results=unknown)
    with pytest.raises(ValueError, match="not in results"):
        generate_markdown_table(results, significance_results=unknown)


@pytest.mark.parametrize("format", ["latex", "markdown"])
def test_significance_table_rejects_empty_results(format: str) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        generate_significance_table({}, format=format)


def test_tables_accept_significance_for_known_methods() -> None:
    results = {"a": _result("a", 1.0), "b": _result("b", 2.0)}
    known = {("a", "b"): _significance("a", "b")}
    assert "p < 0.05" in generate_latex_table(results, significance_results=known)
    assert "p < 0.05" in generate_markdown_table(results, significance_results=known)
    assert "a & b" in generate_significance_table(known)
