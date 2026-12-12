"""Every method tied for the best mean is marked best, not just the first."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.utils.experiments import AggregatedResults, MetricSummary
from alberta_framework.utils.export import generate_latex_table, generate_markdown_table

pytestmark = pytest.mark.unit

_METRIC = "squared_error"


def _result(name: str, value: float) -> AggregatedResults:
    values = np.asarray([value], dtype=np.float64)
    return AggregatedResults(
        config_name=name,
        seeds=[17],
        metric_arrays={_METRIC: values.reshape(1, 1)},
        summary={
            _METRIC: MetricSummary(
                mean=value,
                std=0.0,
                min=value,
                max=value,
                n_seeds=1,
                values=values,
            )
        },
    )


def _tied_results() -> dict[str, AggregatedResults]:
    return {
        "alpha": _result("alpha", 1.0),
        "beta": _result("beta", 1.0),
        "gamma": _result("gamma", 2.0),
    }


def test_markdown_table_bolds_every_tied_best() -> None:
    table = generate_markdown_table(_tied_results())
    assert "| alpha | **1.0000**" in table
    assert "| beta | **1.0000**" in table
    assert "| gamma | 2.0000" in table


def test_latex_table_bolds_every_tied_best() -> None:
    table = generate_latex_table(_tied_results())
    assert table.count(r"\textbf{1.0000}") == 2
    assert r"\textbf{2.0000}" not in table


def test_final_performance_bars_highlight_every_tied_best() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    from alberta_framework.utils.visualization import plot_final_performance_bars

    fig, ax = plot_final_performance_bars(_tied_results())
    try:
        bars = ax.containers[0]
        edge_colors = [bar.get_edgecolor() for bar in bars]
        gold = matplotlib.colors.to_rgba("gold")
        assert edge_colors[0] == gold
        assert edge_colors[1] == gold
        assert edge_colors[2] != gold
    finally:
        matplotlib.pyplot.close(fig)
