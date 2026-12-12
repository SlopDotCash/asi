"""Host-method hostile containers in visualization must fail closed."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from alberta_framework.utils import visualization as viz  # noqa: E402
from alberta_framework.utils.experiments import (  # noqa: E402
    AggregatedResults,
    MetricSummary,
)

pytestmark = pytest.mark.unit


def _agg() -> AggregatedResults:
    return AggregatedResults(
        config_name="c",
        seeds=[0, 1],
        metric_arrays={"m": np.array([[1.0, 2.0], [3.0, 4.0]])},
        summary={
            "m": MetricSummary(
                mean=2.5, std=0.5, min=1.0, max=4.0, n_seeds=2,
                values=np.array([1.5, 3.5]),
            )
        },
    )


@pytest.mark.parametrize("results", [None, [_agg()], "ab", 5])
def test_plot_helpers_reject_non_dictionary_results(results: object) -> None:
    with pytest.raises(ValueError, match="results must be an exact dictionary"):
        viz.plot_learning_curves(results, metric="m")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="results must be an exact dictionary"):
        viz.plot_final_performance_bars(results, metric="m")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="results must be an exact dictionary"):
        viz.plot_step_size_evolution(results, metric="m")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="results must be an exact dictionary"):
        viz.plot_hyperparameter_heatmap(  # type: ignore[arg-type]
            results, "p1", [1], "p2", [2], metric="m"
        )


@pytest.mark.parametrize("metric", [None, 5, ["m"]])
def test_plot_helpers_reject_non_string_metric(metric: object) -> None:
    results = {"c": _agg()}
    with pytest.raises(ValueError, match="metric must be an exact string"):
        viz.plot_learning_curves(results, metric=metric)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="metric must be an exact string"):
        viz.plot_final_performance_bars(results, metric=metric)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="metric must be an exact string"):
        viz.plot_step_size_evolution(results, metric=metric)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="metric must be an exact string"):
        viz.plot_hyperparameter_heatmap(  # type: ignore[arg-type]
            results, "p1", [1], "p2", [2], metric=metric
        )


def test_plot_helpers_reject_non_aggregate_values() -> None:
    with pytest.raises(TypeError, match="AggregatedResults"):
        viz.plot_learning_curves({"c": 123}, metric="m")  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="AggregatedResults"):
        viz.plot_final_performance_bars({"c": 123}, metric="m")  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="AggregatedResults"):
        viz.plot_step_size_evolution({"c": 123}, metric="m")  # type: ignore[dict-item]


def test_bars_reject_unknown_metric_as_value_error() -> None:
    with pytest.raises(ValueError, match="metric 'nope'"):
        viz.plot_final_performance_bars({"c": _agg()}, metric="nope")


@pytest.mark.parametrize("colors", [["red"], "red", 5])
def test_plot_helpers_reject_non_dictionary_colors(colors: object) -> None:
    with pytest.raises(ValueError, match="colors must be an exact dictionary"):
        viz.plot_learning_curves({"c": _agg()}, metric="m", colors=colors)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="colors must be an exact dictionary"):
        viz.plot_final_performance_bars({"c": _agg()}, metric="m", colors=colors)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="colors must be an exact dictionary"):
        viz.plot_step_size_evolution({"c": _agg()}, metric="m", colors=colors)  # type: ignore[arg-type]


def test_curves_reject_non_dictionary_labels() -> None:
    with pytest.raises(ValueError, match="labels must be an exact dictionary"):
        viz.plot_learning_curves({"c": _agg()}, metric="m", labels=["x"])  # type: ignore[arg-type]


def test_bars_reject_non_dictionary_significance_results() -> None:
    """A list used to be silently ignored by the marker lookup."""
    with pytest.raises(
        ValueError, match="significance_results must be an exact dictionary"
    ):
        viz.plot_final_performance_bars(
            {"c": _agg(), "d": _agg()},
            metric="m",
            significance_results=[1],  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"param1_name": 123},
        {"param2_name": None},
        {"name_pattern": 123},
        {"cmap": 123},
    ],
)
def test_heatmap_rejects_non_string_identities(kwargs: dict[str, object]) -> None:
    call: dict[str, object] = {
        "param1_name": "p1",
        "param1_values": [1],
        "param2_name": "p2",
        "param2_values": [2],
        "metric": "m",
    }
    call.update(kwargs)
    with pytest.raises(ValueError, match="must be an exact string"):
        viz.plot_hyperparameter_heatmap({"1_2": _agg()}, **call)  # type: ignore[arg-type]


def test_save_figure_rejects_non_path_filename(tmp_path: object) -> None:
    fig = plt.figure()
    try:
        with pytest.raises(ValueError, match="filename must be an exact str or Path"):
            viz.save_figure(fig, 123)  # type: ignore[arg-type]
    finally:
        plt.close(fig)


def test_set_publication_style_rejects_non_string_style() -> None:
    with pytest.raises(ValueError, match="style must be an exact string"):
        viz.set_publication_style(style=123)  # type: ignore[arg-type]


def test_plot_helpers_still_accept_valid_inputs() -> None:
    results = {"c": _agg()}
    fig, _ = viz.plot_learning_curves(results, metric="m", window_size=1)
    plt.close(fig)
    fig, _ = viz.plot_final_performance_bars(results, metric="m")
    plt.close(fig)
    fig, _ = viz.plot_step_size_evolution(results, metric="m")
    plt.close(fig)
    fig, _ = viz.plot_hyperparameter_heatmap(
        {"1_2": _agg()}, "p1", [1], "p2", [2], metric="m"
    )
    plt.close(fig)
