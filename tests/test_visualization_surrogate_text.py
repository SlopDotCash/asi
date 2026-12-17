"""Surrogate plot text is refused before a figure or style state exists."""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from alberta_framework.utils import visualization  # noqa: E402
from alberta_framework.utils.experiments import (  # noqa: E402
    AggregatedResults,
    MetricSummary,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def isolated_publication_style(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(
        visualization, "_current_style", visualization._current_style.copy()
    )
    with matplotlib.rc_context():
        yield


def _make_aggregated(name: str) -> AggregatedResults:
    squared_error = np.ones((2, 4), dtype=np.float64)
    return AggregatedResults(
        config_name=name,
        seeds=[0, 1],
        metric_arrays={"squared_error": squared_error},
        summary={
            "squared_error": MetricSummary(
                mean=1.0,
                std=0.0,
                min=1.0,
                max=1.0,
                n_seeds=2,
                values=np.ones(2, dtype=np.float64),
            )
        },
    )


def test_surrogate_label_is_refused_before_creating_a_figure() -> None:
    results = {"good": _make_aggregated("good")}
    before = tuple(plt.get_fignums())
    with pytest.raises(ValueError, match="valid UTF-8"):
        visualization.plot_learning_curves(
            results, window_size=2, labels={"good": "bad\ud800"}
        )
    assert tuple(plt.get_fignums()) == before


def test_surrogate_method_name_is_refused_before_creating_a_figure() -> None:
    results = {"bad\ud800": _make_aggregated("bad")}
    before = tuple(plt.get_fignums())
    with pytest.raises(ValueError, match="valid UTF-8"):
        visualization.plot_final_performance_bars(results)
    assert tuple(plt.get_fignums()) == before


def test_surrogate_heatmap_axis_name_is_refused() -> None:
    with pytest.raises(ValueError, match="valid UTF-8"):
        visualization.plot_hyperparameter_heatmap(
            {},
            param1_name="lr\ud800",
            param1_values=["a"],
            param2_name="p2",
            param2_values=[0],
        )


def test_surrogate_style_is_refused_before_mutating_shared_style() -> None:
    before = visualization._current_style.copy()
    with pytest.raises(ValueError, match="valid UTF-8"):
        visualization.set_publication_style(style="bad\ud800")
    assert visualization._current_style == before


def test_ordinary_label_still_plots() -> None:
    results = {"good": _make_aggregated("good")}
    fig, ax = visualization.plot_learning_curves(
        results, window_size=2, labels={"good": "candidate"}
    )
    try:
        assert ax.get_legend_handles_labels()[1] == ["candidate"]
    finally:
        plt.close(fig)
