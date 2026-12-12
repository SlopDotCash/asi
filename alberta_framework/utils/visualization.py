"""Publication-quality visualization utilities.

Provides functions for creating figures suitable for academic papers,
including learning curves, bar plots, heatmaps, and multi-panel figures.
"""

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from alberta_framework._scan_resources import (
    ScanBudget,
    require_parallel_count,
    require_scan_steps,
    require_step_units,
)
from alberta_framework.utils.export import (
    _exported_number,
    _significance_star_count,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from alberta_framework.utils.experiments import AggregatedResults
    from alberta_framework.utils.statistics import SignificanceResult


# Default publication style settings
_DEFAULT_STYLE = {
    "font_size": 10,
    "figure_width": 3.5,  # Single column width in inches
    "figure_height": 2.8,
    "line_width": 1.5,
    "marker_size": 4,
    "dpi": 300,
    "use_latex": False,
}

_current_style = _DEFAULT_STYLE.copy()


def _require_exact_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be an exact bool")
    return value


def _require_exact_str(name: str, value: object) -> str:
    if type(value) is not str:
        raise ValueError(f"{name} must be an exact string")
    return value


def _require_results(results: object) -> dict[str, "AggregatedResults"]:
    """Validate the results container before any ``.items()``/lookup."""
    from alberta_framework.utils.experiments import AggregatedResults

    if type(results) is not dict:
        raise ValueError(
            "results must be an exact dictionary mapping config names "
            "to AggregatedResults"
        )
    for name, agg in results.items():
        _require_exact_str("name", name)
        if not isinstance(agg, AggregatedResults):
            raise TypeError(
                f"AggregatedResults '{name}' must be an AggregatedResults"
            )
        if type(agg.metric_arrays) is not dict or type(agg.summary) is not dict:
            raise ValueError(
                f"AggregatedResults '{name}' metric_arrays and summary "
                "must be exact dictionaries"
            )
    return cast("dict[str, AggregatedResults]", results)


def _require_optional_dict(name: str, value: object) -> None:
    if value is not None and type(value) is not dict:
        raise ValueError(f"{name} must be an exact dictionary or None")


def _require_finite_positive(name: str, value: object) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a real number")
    number = float(cast(Any, value))
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def _require_positive_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an exact int")
    if value <= 0:
        raise ValueError(f"{name} must be a positive int")
    return value


_VIS_GRID_MAX = 10_000
_VIS_WINDOW_BUDGET = ScanBudget("visualization smoothing window", _VIS_GRID_MAX)
_VIS_HEATMAP_BUDGET = ScanBudget(
    "visualization heatmap",
    maximum_steps=_VIS_GRID_MAX,
    maximum_parallel=_VIS_GRID_MAX,
    maximum_step_units=_VIS_GRID_MAX,
)


def _require_bounded_plot_sequence(name: str, values: object) -> int:
    """Return a bounded length without dispatching to untrusted sequence hooks."""

    if type(values) not in (list, tuple, range, np.ndarray):
        raise TypeError(f"{name} must be an exact list, tuple, range, or NumPy array")
    return len(cast(Any, values))


def set_publication_style(
    font_size: int = 10,
    use_latex: bool = False,
    figure_width: float = 3.5,
    figure_height: float | None = None,
    style: str = "seaborn-v0_8-whitegrid",
) -> None:
    """Set matplotlib style for publication-quality figures.

    Args:
        font_size: Base font size
        use_latex: Whether to use LaTeX for text rendering
        figure_width: Default figure width in inches
        figure_height: Default figure height (auto if None)
        style: Matplotlib style to use
    """
    _require_exact_str("style", style)
    font_size_value = _require_finite_positive("font_size", font_size)
    use_latex = _require_exact_bool("use_latex", use_latex)
    figure_width = _require_finite_positive("figure_width", figure_width)
    if figure_height is not None:
        figure_height = _require_finite_positive("figure_height", figure_height)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required. Install with: pip install matplotlib")

    # Update current style
    _current_style["font_size"] = font_size_value
    _current_style["figure_width"] = figure_width
    _current_style["use_latex"] = use_latex
    if figure_height is not None:
        _current_style["figure_height"] = figure_height
    else:
        _current_style["figure_height"] = figure_width * 0.8

    # Try to use the requested style, fall back to default if not available
    try:
        plt.style.use(style)
    except OSError:
        # Style not available, use defaults
        pass

    # Configure matplotlib
    plt.rcParams.update(
        {
            "font.size": font_size_value,
            "axes.labelsize": font_size_value,
            "axes.titlesize": font_size_value + 1,
            "xtick.labelsize": font_size_value - 1,
            "ytick.labelsize": font_size_value - 1,
            "legend.fontsize": font_size_value - 1,
            "figure.figsize": (_current_style["figure_width"], _current_style["figure_height"]),
            "figure.dpi": _current_style["dpi"],
            "savefig.dpi": _current_style["dpi"],
            "lines.linewidth": _current_style["line_width"],
            "lines.markersize": _current_style["marker_size"],
            "text.usetex": use_latex,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.3,
        }
    )

    if use_latex:
        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Computer Modern Roman"],
            }
        )


def plot_learning_curves(
    results: dict[str, "AggregatedResults"],
    metric: str = "squared_error",
    show_ci: bool = True,
    log_scale: bool = True,
    window_size: int = 100,
    ax: "Axes | None" = None,
    colors: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
) -> tuple["Figure", "Axes"]:
    """Plot learning curves with confidence intervals.

    Args:
        results: Dictionary mapping config name to AggregatedResults
        metric: Metric to plot
        show_ci: Whether to show confidence intervals
        log_scale: Whether to use log scale for y-axis
        window_size: Window size for running mean smoothing
        ax: Existing axes to plot on (creates new figure if None)
        colors: Optional custom colors for each method
        labels: Optional custom labels for legend

    Returns:
        Tuple of (figure, axes)
    """
    results = _require_results(results)
    _require_exact_str("metric", metric)
    _require_optional_dict("colors", colors)
    _require_optional_dict("labels", labels)
    show_ci = _require_exact_bool("show_ci", show_ci)
    log_scale = _require_exact_bool("log_scale", log_scale)
    window_size = require_scan_steps(
        "window_size",
        _require_positive_int("window_size", window_size),
        _VIS_WINDOW_BUDGET,
    )
    if not results:
        raise ValueError("plot_learning_curves requires at least one result")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required. Install with: pip install matplotlib")

    from alberta_framework.utils.metrics import compute_running_mean
    from alberta_framework.utils.statistics import compute_timeseries_statistics

    series_to_plot: list[
        tuple[int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for i, (name, agg) in enumerate(results.items()):
        if metric not in agg.metric_arrays:
            raise ValueError(
                f"plot_learning_curves requires metric '{metric}' in result '{name}'"
            )
        metric_array = np.asarray(agg.metric_arrays[metric])
        if (
            metric_array.ndim != 2
            or metric_array.shape[0] == 0
            or metric_array.shape[1] == 0
            or not np.all(np.isfinite(metric_array))
        ):
            compute_timeseries_statistics(np.asarray(metric_array, dtype=np.float64))

        # Smooth each seed individually, then compute statistics
        smoothed = np.array(
            [
                compute_running_mean(metric_array[seed_idx], window_size)
                for seed_idx in range(metric_array.shape[0])
            ]
        )

        # ``compute_running_mean`` marks every position NaN when the trace is
        # shorter than the requested window. Preserve this plotting API's
        # established raw short-trace fallback; otherwise drop the leading
        # NaN prefix before plotting or computing confidence intervals.
        if metric_array.shape[1] < window_size:
            smoothed = np.asarray(metric_array, dtype=np.float64)
            first_complete_window = 0
        else:
            first_complete_window = window_size - 1
            smoothed = smoothed[:, first_complete_window:]

        mean, ci_lower, ci_upper = compute_timeseries_statistics(smoothed)
        steps = np.arange(first_complete_window, first_complete_window + len(mean))
        series_to_plot.append((i, name, steps, mean, ci_lower, ci_upper))

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = cast("Figure", ax.figure)
    # Default colors
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, name, steps, mean, ci_lower, ci_upper in series_to_plot:
        color = (colors or {}).get(name, default_colors[i % len(default_colors)])
        label = (labels or {}).get(name, name)
        ax.plot(steps, mean, color=color, label=label, linewidth=_current_style["line_width"])

        if show_ci:
            ax.fill_between(steps, ci_lower, ci_upper, color=color, alpha=0.2)

    ax.set_xlabel("Time Step")
    ax.set_ylabel(_metric_to_label(metric))
    if log_scale:
        ax.set_yscale("log")
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig, ax


def plot_final_performance_bars(
    results: dict[str, "AggregatedResults"],
    metric: str = "squared_error",
    show_significance: bool = True,
    significance_results: dict[tuple[str, str], "SignificanceResult"] | None = None,
    ax: "Axes | None" = None,
    colors: dict[str, str] | None = None,
    lower_is_better: bool = True,
) -> tuple["Figure", "Axes"]:
    """Plot final performance as bar chart with error bars.

    Args:
        results: Dictionary mapping config name to AggregatedResults
        metric: Metric to plot
        show_significance: Whether to show significance markers
        significance_results: Pairwise significance test results
        ax: Existing axes to plot on (creates new figure if None)
        colors: Optional custom colors for each method
        lower_is_better: Whether lower values are better

    Returns:
        Tuple of (figure, axes)
    """
    results = _require_results(results)
    _require_exact_str("metric", metric)
    _require_optional_dict("colors", colors)
    _require_optional_dict("significance_results", significance_results)
    show_significance = _require_exact_bool("show_significance", show_significance)
    lower_is_better = _require_exact_bool("lower_is_better", lower_is_better)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required. Install with: pip install matplotlib")

    names = list(results.keys())
    if not names:
        raise ValueError("plot_final_performance_bars requires at least one result")
    from alberta_framework.utils.statistics import common_final_window

    for name in names:
        agg = results[name]
        if (
            type(agg.metric_arrays) is not dict
            or metric not in agg.metric_arrays
            or type(agg.summary) is not dict
            or metric not in agg.summary
        ):
            raise ValueError(
                f"plot_final_performance_bars requires metric '{metric}' "
                f"in result '{name}'"
            )
    common_final_window(
        {name: int(results[name].metric_arrays[metric].shape[1]) for name in names},
        100,
        metric,
    )
    means = [results[name].summary[metric].mean for name in names]
    stds = [results[name].summary[metric].std for name in names]
    means_arr = np.asarray(means, dtype=np.float64)
    stds_arr = np.asarray(stds, dtype=np.float64)
    if (
        not np.all(np.isfinite(means_arr))
        or not np.all(np.isfinite(stds_arr))
        or bool(np.any(stds_arr < 0.0))
    ):
        raise ValueError("plot_final_performance_bars requires finite metric means and stds")

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = cast("Figure", ax.figure)

    # Default colors
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    x = np.arange(len(names))
    bar_colors = [
        (colors or {}).get(name, default_colors[i % len(default_colors)])
        for i, name in enumerate(names)
    ]

    bars = ax.bar(
        x, means, yerr=stds, capsize=3, color=bar_colors, edgecolor="black", linewidth=0.5
    )

    # Find best and mark it
    if lower_is_better:
        best_idx = int(np.argmin(means))
    else:
        best_idx = int(np.argmax(means))

    bars[best_idx].set_edgecolor("gold")
    bars[best_idx].set_linewidth(2)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel(_metric_to_label(metric))

    # Add significance markers if provided
    if show_significance and significance_results:
        best_name = names[best_idx]
        y_top = max(m + s for m, s in zip(means, stds, strict=False))
        y_bot = min(min(0.0, m - s) for m, s in zip(means, stds, strict=False))
        y_span = max(y_top - y_bot, max(abs(y_top), 1.0))
        y_offset = max(y_span * 0.05, 1e-4)

        for i, name in enumerate(names):
            if name == best_name:
                continue

            marker = _get_significance_marker_for_plot(name, best_name, significance_results)
            if marker:
                ax.annotate(
                    marker,
                    (i, means[i] + stds[i] + y_offset),
                    ha="center",
                    fontsize=_current_style["font_size"],
                )

    fig.tight_layout()
    return fig, ax


def plot_hyperparameter_heatmap(
    results: dict[str, "AggregatedResults"],
    param1_name: str,
    param1_values: list[Any],
    param2_name: str,
    param2_values: list[Any],
    metric: str = "squared_error",
    name_pattern: str = "{p1}_{p2}",
    ax: "Axes | None" = None,
    cmap: str = "viridis_r",
    lower_is_better: bool = True,
) -> tuple["Figure", "Axes"]:
    """Plot hyperparameter sensitivity heatmap.

    Args:
        results: Dictionary mapping config name to AggregatedResults
        param1_name: Name of first parameter (y-axis)
        param1_values: Values of first parameter
        param2_name: Name of second parameter (x-axis)
        param2_values: Values of second parameter
        metric: Metric to plot
        name_pattern: Pattern to generate config names (use {p1}, {p2})
        ax: Existing axes to plot on
        cmap: Colormap to use
        lower_is_better: Whether lower values are better

    Returns:
        Tuple of (figure, axes)
    """
    results = _require_results(results)
    _require_exact_str("metric", metric)
    _require_exact_str("param1_name", param1_name)
    _require_exact_str("param2_name", param2_name)
    _require_exact_str("name_pattern", name_pattern)
    _require_exact_str("cmap", cmap)
    lower_is_better = _require_exact_bool("lower_is_better", lower_is_better)
    n1 = require_scan_steps(
        "param1_values length",
        _require_bounded_plot_sequence("param1_values", param1_values),
        _VIS_HEATMAP_BUDGET,
    )
    n2 = require_parallel_count(
        "param2_values length",
        _require_bounded_plot_sequence("param2_values", param2_values),
        _VIS_HEATMAP_BUDGET,
    )
    require_step_units(n1, n2, _VIS_HEATMAP_BUDGET)

    # Missing configurations/metrics are intentionally represented as NaN,
    # but a resolved cell is evidence and must not use the same sentinel for a
    # poisoned summary. Validate the complete grid before creating a figure so
    # callers cannot mistake a partially rendered plot for an accepted one.
    data = np.full((n1, n2), np.nan, dtype=np.float64)
    for i, p1 in enumerate(param1_values):
        for j, p2 in enumerate(param2_values):
            name = name_pattern.format(p1=p1, p2=p2)
            if name in results and metric in results[name].summary:
                try:
                    data[i, j] = float(
                        _exported_number(results[name].summary[metric].mean)
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"heatmap metric mean for {name} must be a finite "
                        "canonical number"
                    ) from exc

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required. Install with: pip install matplotlib")

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = cast("Figure", ax.figure)

    if lower_is_better:
        cmap_to_use = cmap
    else:
        cmap_to_use = cmap.replace("_r", "") if "_r" in cmap else f"{cmap}_r"

    im = ax.imshow(data, cmap=cmap_to_use, aspect="auto")
    ax.set_xticks(np.arange(len(param2_values)))
    ax.set_yticks(np.arange(len(param1_values)))
    ax.set_xticklabels([str(v) for v in param2_values])
    ax.set_yticklabels([str(v) for v in param1_values])
    ax.set_xlabel(param2_name)
    ax.set_ylabel(param1_name)

    # Add colorbar
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(_metric_to_label(metric))

    # Add value annotations
    finite_values = data[~np.isnan(data)]
    if finite_values.size > 0:
        heatmap_scale = float(np.max(np.abs(finite_values)))
        heatmap_mean = (
            0.0
            if heatmap_scale == 0.0
            else float(np.mean(finite_values / heatmap_scale) * heatmap_scale)
        )
    else:
        heatmap_mean = float("nan")
    for i in range(len(param1_values)):
        for j in range(len(param2_values)):
            if not np.isnan(data[i, j]):
                text_color = "white" if data[i, j] > heatmap_mean else "black"
                ax.annotate(
                    f"{data[i, j]:.3f}",
                    (j, i),
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=_current_style["font_size"] - 2,
                )

    fig.tight_layout()
    return fig, ax


def plot_step_size_evolution(
    results: dict[str, "AggregatedResults"],
    metric: str = "mean_step_size",
    show_ci: bool = True,
    ax: "Axes | None" = None,
    colors: dict[str, str] | None = None,
) -> tuple["Figure", "Axes"]:
    """Plot step-size evolution over time.

    Args:
        results: Dictionary mapping config name to AggregatedResults
        metric: Step-size metric to plot
        show_ci: Whether to show confidence intervals
        ax: Existing axes to plot on
        colors: Optional custom colors

    Returns:
        Tuple of (figure, axes)
    """
    results = _require_results(results)
    _require_exact_str("metric", metric)
    _require_optional_dict("colors", colors)
    show_ci = _require_exact_bool("show_ci", show_ci)
    if not any(
        type(agg.metric_arrays) is dict and metric in agg.metric_arrays
        for agg in results.values()
    ):
        raise ValueError(f"plot_step_size_evolution found no result with metric '{metric}'")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required. Install with: pip install matplotlib")

    from alberta_framework.utils.statistics import compute_timeseries_statistics

    series_to_plot: list[
        tuple[int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for i, (name, agg) in enumerate(results.items()):
        if metric not in agg.metric_arrays:
            continue

        metric_array = agg.metric_arrays[metric]
        mean, ci_lower, ci_upper = compute_timeseries_statistics(metric_array)
        steps = np.arange(len(mean))
        series_to_plot.append((i, name, steps, mean, ci_lower, ci_upper))

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = cast("Figure", ax.figure)
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, name, steps, mean, ci_lower, ci_upper in series_to_plot:
        color = (colors or {}).get(name, default_colors[i % len(default_colors)])
        ax.plot(steps, mean, color=color, label=name, linewidth=_current_style["line_width"])
        if show_ci:
            ax.fill_between(steps, ci_lower, ci_upper, color=color, alpha=0.2)

    ax.set_xlabel("Time Step")
    ax.set_ylabel("Step Size")
    ax.set_yscale("log")
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig, ax


def create_comparison_figure(
    results: dict[str, "AggregatedResults"],
    significance_results: dict[tuple[str, str], "SignificanceResult"] | None = None,
    metric: str = "squared_error",
    step_size_metric: str = "mean_step_size",
) -> "Figure":
    """Create a 2x2 multi-panel comparison figure.

    Panels:
    - Top-left: Learning curves
    - Top-right: Final performance bars
    - Bottom-left: Step-size evolution
    - Bottom-right: Cumulative error

    Args:
        results: Dictionary mapping config name to AggregatedResults
        significance_results: Optional pairwise significance test results
        metric: Error metric to use
        step_size_metric: Step-size metric to use

    Returns:
        Figure with 4 subplots
    """
    results = _require_results(results)
    _require_exact_str("metric", metric)
    _require_exact_str("step_size_metric", step_size_metric)
    _require_optional_dict("significance_results", significance_results)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required. Install with: pip install matplotlib")

    fig, axes = plt.subplots(2, 2, figsize=(7, 5.6))
    try:
        # Top-left: Learning curves
        plot_learning_curves(results, metric=metric, ax=axes[0, 0])
        axes[0, 0].set_title("Learning Curves")

        # Top-right: Final performance bars
        plot_final_performance_bars(
            results,
            metric=metric,
            significance_results=significance_results,
            ax=axes[0, 1],
        )
        axes[0, 1].set_title("Final Performance")

        # Bottom-left: Step-size evolution (if available)
        has_step_sizes = any(step_size_metric in agg.metric_arrays for agg in results.values())
        if has_step_sizes:
            plot_step_size_evolution(results, metric=step_size_metric, ax=axes[1, 0])
            axes[1, 0].set_title("Step-Size Evolution")
        else:
            axes[1, 0].text(
                0.5,
                0.5,
                "Step-size data\nnot available",
                ha="center",
                va="center",
                transform=axes[1, 0].transAxes,
            )
            axes[1, 0].set_title("Step-Size Evolution")

        # Bottom-right: Cumulative error
        _plot_cumulative_error(results, metric=metric, ax=axes[1, 1])
        axes[1, 1].set_title("Cumulative Error")

        fig.tight_layout()
    except Exception:
        plt.close(fig)
        raise
    return fig


def _plot_cumulative_error(
    results: dict[str, "AggregatedResults"],
    metric: str,
    ax: "Axes",
) -> None:
    """Plot cumulative error."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    from alberta_framework.utils.statistics import compute_timeseries_statistics

    series_to_plot: list[
        tuple[int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for i, (name, agg) in enumerate(results.items()):
        if metric not in agg.metric_arrays:
            raise ValueError(
                f"_plot_cumulative_error requires metric '{metric}' in result '{name}'"
            )
        metric_array = np.asarray(agg.metric_arrays[metric])
        if (
            metric_array.ndim != 2
            or metric_array.shape[0] == 0
            or metric_array.shape[1] == 0
            or not np.all(np.isfinite(metric_array))
        ):
            compute_timeseries_statistics(np.asarray(metric_array, dtype=np.float64))

        # Accumulate in float64 so finite float32 error traces do not overflow
        # single-precision limits before timeseries statistics are computed.
        cumsum_array = np.cumsum(
            np.asarray(metric_array, dtype=np.float64),
            axis=1,
            dtype=np.float64,
        )
        mean, ci_lower, ci_upper = compute_timeseries_statistics(cumsum_array)
        steps = np.arange(len(mean))
        series_to_plot.append((i, name, steps, mean, ci_lower, ci_upper))

    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, name, steps, mean, ci_lower, ci_upper in series_to_plot:
        color = default_colors[i % len(default_colors)]
        ax.plot(steps, mean, color=color, label=name, linewidth=_current_style["line_width"])
        ax.fill_between(steps, ci_lower, ci_upper, color=color, alpha=0.2)

    ax.set_xlabel("Time Step")
    ax.set_ylabel("Cumulative Error")
    ax.legend(loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.3)


def save_figure(
    fig: "Figure",
    filename: str | Path,
    formats: list[str] | None = None,
    dpi: int = 300,
    transparent: bool = False,
) -> list[Path]:
    """Save figure to multiple formats.

    Args:
        fig: Matplotlib figure to save
        filename: Base filename (without extension)
        formats: List of formats to save (default: ["pdf", "png"])
        dpi: Resolution for raster formats
        transparent: Whether to use transparent background

    Returns:
        List of saved file paths
    """
    if formats is None:
        formats = ["pdf", "png"]
    if type(formats) is not list or not formats:
        raise ValueError("formats must be a non-empty exact list of format names")
    if any(type(fmt) is not str for fmt in formats):
        raise ValueError("formats must contain exact format-name strings")
    if len(set(formats)) != len(formats):
        raise ValueError("formats must not contain duplicate format names")
    if type(dpi) is not int or dpi <= 0:
        raise ValueError("dpi must be a positive exact int")
    transparent = _require_exact_bool("transparent", transparent)

    if type(filename) is not str and not isinstance(filename, Path):
        raise ValueError("filename must be an exact str or Path")
    filename = Path(filename)
    if not filename.name or filename.suffix:
        raise ValueError("filename must be a base name without an extension")
    # Refuse the whole request up front so a late bad format cannot leave a
    # partial artifact set behind.
    supported_formats = fig.canvas.get_supported_filetypes()
    unsupported = [fmt for fmt in formats if fmt not in supported_formats]
    if unsupported:
        raise ValueError(f"formats contains unsupported format names: {unsupported}")
    filename.parent.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for fmt in formats:
        path = filename.with_suffix(f".{fmt}")
        fig.savefig(
            path,
            format=fmt,
            dpi=dpi,
            bbox_inches="tight",
            transparent=transparent,
        )
        saved_paths.append(path)

    return saved_paths


def _metric_to_label(metric: str) -> str:
    """Convert metric name to human-readable label."""
    labels = {
        "squared_error": "Squared Error",
        "error": "Error",
        "mean_step_size": "Mean Step Size",
        "max_step_size": "Max Step Size",
        "min_step_size": "Min Step Size",
    }
    return labels.get(metric, metric.replace("_", " ").title())


def _get_significance_marker_for_plot(
    name: str,
    best_name: str,
    significance_results: dict[tuple[str, str], "SignificanceResult"],
) -> str:
    """Get significance marker for plot annotation."""
    key1 = (name, best_name)
    key2 = (best_name, name)

    if key1 in significance_results:
        result = significance_results[key1]
    elif key2 in significance_results:
        result = significance_results[key2]
    else:
        return ""

    if not result.significant:
        return ""

    stars = _significance_star_count(
        result.p_value,
        result.alpha,
    )
    return "*" * stars
