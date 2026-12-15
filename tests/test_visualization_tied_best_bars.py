"""Tied best means in the final-performance bar chart are all best."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from alberta_framework.utils import visualization  # noqa: E402
from alberta_framework.utils.experiments import (  # noqa: E402
    AggregatedResults,
    MetricSummary,
)
from alberta_framework.utils.statistics import SignificanceResult  # noqa: E402

pytestmark = pytest.mark.unit


def _make_aggregated(name: str, mean: float) -> AggregatedResults:
    trace = np.full((2, 4), mean, dtype=np.float64)
    return AggregatedResults(
        config_name=name,
        seeds=[0, 1],
        metric_arrays={"squared_error": trace},
        summary={
            "squared_error": MetricSummary(
                mean=mean,
                std=0.0,
                min=mean,
                max=mean,
                n_seeds=2,
                values=np.full(2, mean, dtype=np.float64),
            )
        },
    )


@pytest.mark.parametrize(
    ("means", "lower_is_better", "best"),
    [
        ([1.0, 1.0, 2.0], True, [0, 1]),
        ([2.0, 2.0, 1.0], False, [0, 1]),
        ([1.0, 2.0, 3.0], True, [0]),
    ],
)
def test_every_tied_best_bar_gets_the_gold_edge(
    means: list[float],
    lower_is_better: bool,
    best: list[int],
) -> None:
    names = ["a", "b", "c"]
    results = {
        name: _make_aggregated(name, mean)
        for name, mean in zip(names, means, strict=True)
    }
    fig, ax = visualization.plot_final_performance_bars(
        results,
        lower_is_better=lower_is_better,
        show_significance=False,
    )
    try:
        gold = mcolors.to_rgba("gold")
        for i, bar in enumerate(ax.patches):
            if i in best:
                assert bar.get_edgecolor() == gold
                assert bar.get_linewidth() == 2
            else:
                assert bar.get_edgecolor() != gold
    finally:
        plt.close(fig)


def test_tied_best_bar_gets_no_significance_marker_against_its_twin() -> None:
    results = {
        "a": _make_aggregated("a", 1.0),
        "b": _make_aggregated("b", 1.0),
        "c": _make_aggregated("c", 2.0),
    }
    significance = {
        ("b", "a"): SignificanceResult(
            test_name="ttest",
            statistic=3.0,
            p_value=0.001,
            significant=True,
            alpha=0.05,
            effect_size=1.0,
            method_a="b",
            method_b="a",
        ),
        ("c", "a"): SignificanceResult(
            test_name="ttest",
            statistic=3.0,
            p_value=0.001,
            significant=True,
            alpha=0.05,
            effect_size=1.0,
            method_a="c",
            method_b="a",
        ),
    }
    fig, ax = visualization.plot_final_performance_bars(
        results,
        significance_results=significance,
    )
    try:
        # Only the non-best method "c" (x=2) is annotated; tied-best "b"
        # must not carry a marker for differing from its equal twin "a".
        annotated_x = [text.get_position()[0] for text in ax.texts]
        assert annotated_x == [2]
    finally:
        plt.close(fig)
