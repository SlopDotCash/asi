"""Final-performance bars reject boolean summaries and unusable significance records."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from alberta_framework.utils import visualization  # noqa: E402
from alberta_framework.utils.experiments import AggregatedResults, MetricSummary  # noqa: E402
from alberta_framework.utils.statistics import SignificanceResult  # noqa: E402

pytestmark = pytest.mark.unit


def _result(name: str, value: float, *, mean: Any = None, std: Any = 0.0) -> AggregatedResults:
    return AggregatedResults(
        config_name=name,
        seeds=[0, 1],
        metric_arrays={"squared_error": np.full((2, 5), value, dtype=np.float64)},
        summary={
            "squared_error": MetricSummary(
                mean=value if mean is None else mean,
                std=std,
                min=value,
                max=value,
                n_seeds=2,
                values=np.full(2, value, dtype=np.float64),
            )
        },
    )


def _significance(
    method_a: str, method_b: str, *, p_value: float = 0.001, significant: bool = True
) -> SignificanceResult:
    return SignificanceResult(
        test_name="t",
        statistic=5.0,
        p_value=p_value,
        significant=significant,
        alpha=0.05,
        effect_size=1.0,
        method_a=method_a,
        method_b=method_b,
    )


def test_final_bars_reject_boolean_summary_values_without_leaking_figures() -> None:
    results = {"a": _result("a", 1.0, mean=True, std=False), "b": _result("b", 2.0)}
    before = tuple(plt.get_fignums())

    with pytest.raises(ValueError, match="boolean"):
        visualization.plot_final_performance_bars(results)

    assert tuple(plt.get_fignums()) == before


def test_final_bars_reject_reverse_duplicate_significance() -> None:
    results = {"a": _result("a", 1.0), "b": _result("b", 2.0)}
    significance = {
        ("b", "a"): _significance("b", "a"),
        ("a", "b"): _significance("a", "b", p_value=0.9, significant=False),
    }
    before = tuple(plt.get_fignums())

    with pytest.raises(ValueError, match="reverse duplicate"):
        visualization.plot_final_performance_bars(results, significance_results=significance)

    assert tuple(plt.get_fignums()) == before


def test_final_bars_reject_significance_for_unknown_methods() -> None:
    results = {"a": _result("a", 1.0), "b": _result("b", 2.0)}
    significance = {("b", "typo"): _significance("b", "typo")}
    before = tuple(plt.get_fignums())

    with pytest.raises(ValueError, match="not in results: typo"):
        visualization.plot_final_performance_bars(results, significance_results=significance)

    assert tuple(plt.get_fignums()) == before


def test_final_bars_known_significance_control_still_annotates() -> None:
    results = {"a": _result("a", 1.0), "b": _result("b", 2.0)}
    significance = {("b", "a"): _significance("b", "a")}

    fig, ax = visualization.plot_final_performance_bars(
        results, significance_results=significance
    )
    try:
        assert [float(patch.get_height()) for patch in ax.patches] == [1.0, 2.0]
        assert [text.get_text() for text in ax.texts] == ["**"]
    finally:
        plt.close(fig)
