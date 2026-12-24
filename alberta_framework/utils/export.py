"""Export utilities for experiment results.

Provides functions for exporting results to CSV, JSON, LaTeX tables,
and markdown, suitable for academic publications.
"""

import csv
import hashlib
import io
import json
import math
import os
import secrets
import stat
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from alberta_framework._seed_validation import require_unique_jax_seeds
from alberta_framework.utils.experiments import (
    AggregatedResults,
    MetricSummary,
    _scaled_mean,
    _scaled_std,
)
from alberta_framework.utils.statistics import SignificanceResult, common_final_window

if TYPE_CHECKING:
    import pandas as pd


_INT32_MAX = 2**31 - 1
_MAX_EXPORT_STRING_BYTES = 256
_MAX_EXPORT_FILENAME_BYTES = 200
_PATH_TYPES = frozenset({Path, type(Path())})
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})
_ACTUAL_FLOAT_TYPES = frozenset(
    {float, Fraction, *(np.dtype(code).type for code in ("e", "f", "d", "g"))}
)
_ALLOWED_REAL_TYPES = _ACTUAL_INT_TYPES | _ACTUAL_FLOAT_TYPES
_LATEX_METHOD_NAME_ESCAPES = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
)


def _require_path(value: object, *, name: str = "path") -> Path:
    if type(value) is str:
        return Path(value)
    if type(value) in _PATH_TYPES:
        return Path(cast(Path, value))
    raise ValueError(f"{name} must be an exact str or Path")


def _require_exact_str(
    name: str,
    value: object,
    *,
    maximum: int = _MAX_EXPORT_STRING_BYTES,
) -> str:
    if type(value) is not str:
        raise ValueError(f"{name} must be an exact string")
    if type(maximum) is not int or maximum < 1:
        raise ValueError("export string limit must be a positive exact integer")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be valid UTF-8") from exc
    if len(encoded) > maximum:
        raise ValueError(f"{name} exceeds the {maximum}-byte export limit")
    return value


def _exported_number(value: object) -> str:
    """Return the shortest text that round-trips one finite binary64 value."""
    if type(value) in (bool, np.bool_):
        raise ValueError("refusing to export boolean as numeric measurement")
    if type(value) not in _ALLOWED_REAL_TYPES:
        raise ValueError("refusing to export non-canonical numeric measurement")
    try:
        number = float(cast(Any, value))
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("refusing to export invalid numeric measurement") from exc
    if not math.isfinite(number):
        raise ValueError("refusing to export non-finite measurement")
    return repr(number)


def _require_finite_array(values: NDArray[np.float64], *, name: str) -> None:
    """Reject an array that cannot serve as finite numeric export data."""
    if type(values) is not np.ndarray or values.dtype != np.dtype(np.float64):
        raise ValueError(f"{name} must be an exact float64 NumPy array")
    all_finite = bool(np.all(np.isfinite(values)))
    if not all_finite:
        raise ValueError(f"{name} contains a non-finite measurement")


def _require_exact_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be an exact bool")
    return value


def _checked_export_cells(total: int, increment: int) -> int:
    if increment < 0 or increment > _INT32_MAX - total:
        raise ValueError("export aggregate size must fit signed int32")
    return total + increment


def _preflight_significance_results(
    significance_results: object,
) -> dict[tuple[str, str], SignificanceResult]:
    if type(significance_results) is not dict:
        raise ValueError("significance_results must be an exact dictionary")
    if len(significance_results) > _INT32_MAX:
        raise ValueError("significance result count must fit signed int32")
    seen: set[frozenset[str]] = set()
    for key, result in significance_results.items():
        if type(key) is not tuple or len(key) != 2:
            raise ValueError("significance result keys must be exact method-name pairs")
        name_a, name_b = key
        _require_exact_str("significance method name", name_a)
        _require_exact_str("significance method name", name_b)
        if not name_a or not name_b or name_a == name_b:
            raise ValueError("significance result method names must be distinct and non-empty")
        unordered = frozenset((name_a, name_b))
        if unordered in seen:
            raise ValueError("significance results must not contain reverse duplicate pairs")
        seen.add(unordered)
        if type(result) is not SignificanceResult:
            raise ValueError("significance result must be an exact SignificanceResult")
        _require_exact_str("significance test_name", result.test_name)
        _require_exact_str("significance method_a", result.method_a)
        _require_exact_str("significance method_b", result.method_b)
        if (result.method_a, result.method_b) != key:
            raise ValueError("significance result methods must match its dictionary key")
        _require_exact_bool("significant", result.significant)
        statistic = float(_exported_number(result.statistic))
        p_value = float(_exported_number(result.p_value))
        alpha = float(_exported_number(result.alpha))
        effect_size = float(_exported_number(result.effect_size))
        if not 0.0 <= p_value <= 1.0 or not 0.0 < alpha < 1.0:
            raise ValueError("significance probabilities must lie in their canonical domains")
        if result.significant != (p_value < alpha):
            raise ValueError("significant must match p_value < alpha")
        if not math.isfinite(statistic) or not math.isfinite(effect_size):
            raise ValueError("significance statistics must be finite")
    return significance_results


def _require_filename_component(name: str) -> str:
    _require_exact_str("experiment_name", name, maximum=_MAX_EXPORT_FILENAME_BYTES)
    if not name or name in {".", ".."} or Path(name).name != name or "\x00" in name:
        raise ValueError("experiment_name must be one safe filename component")
    return name


def _preflight_export_results(
    results: dict[str, "AggregatedResults"],
    *,
    metric: str | None = None,
) -> None:
    """Validate the complete aggregate before any export touches the filesystem."""
    if type(results) is not dict:
        raise ValueError("export results must be an exact dictionary")
    if not results:
        raise ValueError("export results must be non-empty")
    if metric is not None:
        _require_exact_str("metric", metric)

    export_cells = 0
    for name, aggregate in results.items():
        _require_exact_str("config name", name)
        if type(aggregate) is not AggregatedResults:
            raise ValueError(f"AggregatedResults {name} must be an exact aggregate record")
        _require_exact_str("aggregate config_name", aggregate.config_name)
        if aggregate.config_name != name:
            raise ValueError(f"AggregatedResults {name} config_name must match its dictionary key")
        if type(aggregate.seeds) is not list:
            raise ValueError(f"AggregatedResults {name} seeds must be an exact list")
        seeds = require_unique_jax_seeds(
            aggregate.seeds,
            name=f"AggregatedResults {name} seeds",
        )
        seed_count = len(seeds)
        if seed_count > _INT32_MAX:
            raise ValueError(f"AggregatedResults {name} seed count must fit signed int32")

        if type(aggregate.metric_arrays) is not dict:
            raise ValueError(f"AggregatedResults {name} metric_arrays must be an exact dictionary")
        if type(aggregate.summary) is not dict:
            raise ValueError(f"AggregatedResults {name} summary must be an exact dictionary")
        if not aggregate.metric_arrays:
            raise ValueError(f"AggregatedResults {name} metric_arrays must be non-empty")
        if not aggregate.summary:
            raise ValueError(f"AggregatedResults {name} summary must be non-empty")
        if metric is not None and (
            metric not in aggregate.metric_arrays or metric not in aggregate.summary
        ):
            raise ValueError(
                f"AggregatedResults {name} must contain requested metric {metric} "
                "in both metric_arrays and summary"
            )
        for metric_name in aggregate.metric_arrays:
            _require_exact_str("metric name", metric_name)
        for metric_name in aggregate.summary:
            _require_exact_str("metric name", metric_name)
        if set(aggregate.metric_arrays) != set(aggregate.summary):
            raise ValueError(
                f"AggregatedResults {name} metric_arrays and summary must contain "
                "the same metric names"
            )
        for metric_name, values in aggregate.metric_arrays.items():
            qualified_name = f"AggregatedResults {name} metric {metric_name}"
            _require_finite_array(values, name=qualified_name)
            if values.ndim != 2:
                raise ValueError(f"{qualified_name} must be a two-dimensional seed-by-step array")
            if values.shape[0] != seed_count:
                raise ValueError(
                    f"AggregatedResults {name} seed count ({seed_count}) does not match "
                    f"metric rows ({values.shape[0]}) for {metric_name}"
                )
            if values.shape[1] == 0:
                raise ValueError(f"{qualified_name} must contain at least one metric step")
            export_cells = _checked_export_cells(export_cells, int(values.size))

        for metric_name, summary in aggregate.summary.items():
            qualified_name = f"AggregatedResults {name} summary {metric_name}"
            if type(summary) is not MetricSummary:
                raise ValueError(f"{qualified_name} must be an exact MetricSummary")
            _require_finite_array(summary.values, name=f"{qualified_name} values")
            if summary.values.ndim != 1:
                raise ValueError(f"{qualified_name} values must be one-dimensional")
            if type(summary.n_seeds) is not int:
                raise ValueError(f"{qualified_name} n_seeds must be a built-in integer")
            value_count = summary.values.shape[0]
            if summary.n_seeds != seed_count or value_count != seed_count:
                raise ValueError(
                    f"{qualified_name} seed counts disagree: seeds={seed_count}, "
                    f"n_seeds={summary.n_seeds}, values={value_count}"
                )
            metric_values = aggregate.metric_arrays[metric_name]
            final_window = min(100, metric_values.shape[1])
            final_steps = metric_values[:, -final_window:]
            # aggregate_metrics reduces with _scaled_mean, which can differ from
            # np.mean in the last bit; both are exact reductions of this trace.
            with np.errstate(over="ignore", invalid="ignore"):
                plain_values = np.mean(final_steps, axis=1)
            if not (
                np.array_equal(summary.values, plain_values)
                or np.array_equal(summary.values, _scaled_mean(final_steps, axis=1))
            ):
                raise ValueError(
                    f"{qualified_name} values do not match the raw metric trace"
                )
            for statistic in (summary.mean, summary.std, summary.min, summary.max):
                _exported_number(statistic)
            with np.errstate(over="ignore", invalid="ignore"):
                expected_statistics = (
                    float(np.mean(summary.values)),
                    float(np.std(summary.values, ddof=1)) if seed_count > 1 else 0.0,
                    float(np.min(summary.values)),
                    float(np.max(summary.values)),
                )
            # aggregate_metrics reduces with _scaled_mean/_scaled_std, which also
            # recovers reductions whose intermediate sum/squares leave float64.
            scaled_statistics = (
                float(_scaled_mean(summary.values, axis=0)),
                float(_scaled_std(summary.values, axis=0)) if seed_count > 1 else 0.0,
                expected_statistics[2],
                expected_statistics[3],
            )
            actual_statistics = tuple(
                float(_exported_number(value))
                for value in (summary.mean, summary.std, summary.min, summary.max)
            )
            if actual_statistics not in (expected_statistics, scaled_statistics):
                raise ValueError(f"{qualified_name} statistics do not match values")
            export_cells = _checked_export_cells(export_cells, int(summary.values.size))

    if metric is not None:
        # A metric-ranked export compares the configs' final-value summaries,
        # each averaged over min(100, n_steps) steps by aggregate_metrics; the
        # comparison is only meaningful when that window agrees across configs.
        common_final_window(
            {
                name: int(aggregate.metric_arrays[metric].shape[1])
                for name, aggregate in results.items()
            },
            100,
            metric,
        )


def _write_text_atomically(filepath: Path, payload: str) -> None:
    """Replace ``filepath`` only after complete text is staged beside it."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    # The umask controls new reports. Keep any stricter permissions already
    # set on a regular report when publishing its replacement.
    create_mode = 0o666
    try:
        previous = filepath.lstat()
    except FileNotFoundError:
        pass
    else:
        if stat.S_ISREG(previous.st_mode):
            create_mode &= stat.S_IMODE(previous.st_mode)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    while True:
        temporary = filepath.parent / f".{filepath.name}.{secrets.token_hex(8)}.tmp"
        try:
            descriptor = os.open(temporary, flags, create_mode)
        except FileExistsError:
            continue
        break
    open_descriptor: int | None = descriptor
    try:
        handle = os.fdopen(descriptor, "w", encoding="utf-8", newline="")
        open_descriptor = None
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, filepath)
    finally:
        if open_descriptor is not None:
            os.close(open_descriptor)
        temporary.unlink(missing_ok=True)


def export_to_csv(
    results: dict[str, "AggregatedResults"],
    filepath: str | Path,
    metric: str = "squared_error",
    include_timeseries: bool = False,
) -> None:
    """Export results to CSV file.

    Args:
        results: Dictionary mapping config name to AggregatedResults
        filepath: Path to output CSV file
        metric: Metric to export
        include_timeseries: Whether to include full timeseries (large!)
    """
    filepath = _require_path(filepath, name="filepath")
    _require_exact_str("metric", metric)
    include_timeseries = _require_exact_bool("include_timeseries", include_timeseries)

    if include_timeseries:
        _export_timeseries_csv(results, filepath, metric)
    else:
        _export_summary_csv(results, filepath, metric)


def _export_summary_csv(
    results: dict[str, "AggregatedResults"],
    filepath: Path,
    metric: str,
) -> None:
    """Export summary statistics to CSV."""
    _preflight_export_results(results, metric=metric)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["config", "mean", "std", "min", "max", "n_seeds"])

    for name, agg in results.items():
        summary = agg.summary[metric]
        mean = _exported_number(summary.mean)
        std = _exported_number(summary.std)
        minimum = _exported_number(summary.min)
        maximum = _exported_number(summary.max)
        writer.writerow(
            [
                name,
                mean,
                std,
                minimum,
                maximum,
                summary.n_seeds,
            ]
        )

    _write_text_atomically(filepath, output.getvalue())


def _export_timeseries_csv(
    results: dict[str, "AggregatedResults"],
    filepath: Path,
    metric: str,
) -> None:
    """Export full timeseries to CSV."""
    _preflight_export_results(results, metric=metric)

    output = io.StringIO(newline="")
    writer = csv.writer(output)

    max_steps = max(agg.metric_arrays[metric].shape[1] for agg in results.values())

    headers = ["step"]
    for name, agg in results.items():
        for seed in agg.seeds:
            headers.append(f"{name}_seed{seed}")
    writer.writerow(headers)

    for step in range(max_steps):
        row: list[str | int] = [step]
        for agg in results.values():
            arr = agg.metric_arrays[metric]
            n_seeds = arr.shape[0]
            n_steps = arr.shape[1]
            for seed_idx in range(n_seeds):
                if step < n_steps:
                    row.append(_exported_number(arr[seed_idx, step]))
                else:
                    row.append("")
        writer.writerow(row)

    _write_text_atomically(filepath, output.getvalue())


def export_to_json(
    results: dict[str, "AggregatedResults"],
    filepath: str | Path,
    include_timeseries: bool = False,
) -> None:
    """Export results to JSON file.

    Args:
        results: Dictionary mapping config name to AggregatedResults
        filepath: Path to output JSON file
        include_timeseries: Whether to include full timeseries (large!)
    """
    include_timeseries = _require_exact_bool("include_timeseries", include_timeseries)
    _preflight_export_results(results)
    filepath = _require_path(filepath, name="filepath")

    from typing import Any

    data: dict[str, Any] = {}
    for name, agg in results.items():
        summary_data: dict[str, dict[str, Any]] = {}
        for metric_name, summary in agg.summary.items():
            summary_data[metric_name] = {
                "mean": float(_exported_number(summary.mean)),
                "std": float(_exported_number(summary.std)),
                "min": float(_exported_number(summary.min)),
                "max": float(_exported_number(summary.max)),
                "n_seeds": summary.n_seeds,
                "values": summary.values.tolist(),
            }

        config_data: dict[str, Any] = {
            "seeds": agg.seeds,
            "summary": summary_data,
        }

        if include_timeseries:
            config_data["timeseries"] = {
                metric: arr.tolist() for metric, arr in agg.metric_arrays.items()
            }

        data[name] = config_data

    payload = json.dumps(data, indent=2, allow_nan=False)
    _write_text_atomically(filepath, payload)


def _finite_table_summaries(
    results: dict[str, "AggregatedResults"],
    metric: str,
) -> dict[str, "MetricSummary"]:
    """Return display summaries only after validating their rendered statistics."""
    _preflight_export_results(results, metric=metric)
    _require_exact_str("metric", metric)

    summaries: dict[str, MetricSummary] = {}
    for name, aggregate in results.items():
        summary = aggregate.summary[metric]
        mean = float(_exported_number(summary.mean))
        std = float(_exported_number(summary.std))
        minimum = float(_exported_number(summary.min))
        maximum = float(_exported_number(summary.max))
        summaries[name] = summary._replace(mean=mean, std=std, min=minimum, max=maximum)
    return summaries


def _escape_latex_method_name(name: str) -> str:
    """Render method names in one row without re-escaping inserted LaTeX commands."""
    normalized = name.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return normalized.translate(_LATEX_METHOD_NAME_ESCAPES)


def _escape_markdown_method_name(name: str) -> str:
    """Keep method names in one table cell, preserving backslashes and line breaks."""
    return (
        name.replace("\\", "\\\\")
        .replace("|", r"\|")
        .replace("\r\n", "<br>")
        .replace("\r", "<br>")
        .replace("\n", "<br>")
    )


def generate_latex_table(
    results: dict[str, "AggregatedResults"],
    significance_results: dict[tuple[str, str], "SignificanceResult"] | None = None,
    metric: str = "squared_error",
    caption: str = "Experimental Results",
    label: str = "tab:results",
    metric_label: str | None = None,
    lower_is_better: bool = True,
) -> str:
    """Generate a LaTeX table of results.

    Args:
        results: Dictionary mapping config name to AggregatedResults
        significance_results: Optional pairwise significance test results
        metric: Metric to display
        caption: Table caption
        label: LaTeX label for the table
        metric_label: Explicit display label, or the selected metric name by default
        lower_is_better: Whether lower metric values are better

    Returns:
        LaTeX table as a string
    """
    _require_exact_str("metric", metric)
    _require_exact_str("caption", caption)
    _require_exact_str("label", label)
    if metric_label is not None:
        _require_exact_str("metric_label", metric_label)
    lower_is_better = _require_exact_bool("lower_is_better", lower_is_better)
    if significance_results is not None:
        _preflight_significance_results(significance_results)
    return _render_latex_table(
        results, significance_results, metric, caption, label, metric_label, lower_is_better
    )


def _render_latex_table(
    results: dict[str, "AggregatedResults"],
    significance_results: dict[tuple[str, str], "SignificanceResult"] | None,
    metric: str,
    caption: str,
    label: str,
    metric_label: str | None,
    lower_is_better: bool,
) -> str:
    """Render validated metadata, including escaped text derived by the report wrapper."""
    if metric_label is None:
        metric_label = "Error" if metric == "squared_error" else _escape_latex_method_name(metric)
    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{" + caption + "}")
    lines.append(r"\label{" + label + "}")
    lines.append(r"\begin{tabular}{lcc}")
    lines.append(r"\toprule")
    lines.append(r"Method & " + metric_label + r" & Seeds \\")
    lines.append(r"\midrule")

    # Find best result
    summaries = _finite_table_summaries(results, metric)
    if lower_is_better:
        best_name = min(summaries.keys(), key=lambda k: summaries[k].mean)
    else:
        best_name = max(summaries.keys(), key=lambda k: summaries[k].mean)

    for name in results:
        summary = summaries[name]
        mean_str = f"{summary.mean:.4f}"
        std_str = f"{summary.std:.4f}"

        # Bold if best
        if name == best_name:
            value_str = rf"\textbf{{{mean_str}}} $\pm$ {std_str}"
        else:
            value_str = rf"{mean_str} $\pm$ {std_str}"

        # Add significance marker if provided
        if significance_results:
            sig_marker = _get_significance_marker(name, best_name, significance_results)
            value_str += sig_marker

        escaped_name = _escape_latex_method_name(name)
        lines.append(rf"{escaped_name} & {value_str} & {summary.n_seeds} \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    if significance_results:
        lines.append(r"\vspace{0.5em}")
        lines.append(_significance_legend_latex(significance_results))

    lines.append(r"\end{table}")

    return "\n".join(lines)


_LEGACY_MD_LEGEND = "\\* p < 0.05, \\*\\* p < 0.01, \\*\\*\\* p < 0.001"
_LEGACY_LATEX_LEGEND = (
    r"\footnotesize{$^*$ $p < 0.05$, $^{**}$ $p < 0.01$, $^{***}$ $p < 0.001$}"
)
_LATEX_STARS = ("", r"$^{*}$", r"$^{**}$", r"$^{***}$")


def _all_default_alpha(
    significance_results: dict[tuple[str, str], "SignificanceResult"],
) -> bool:
    """True when every stored decision threshold is the historical 0.05."""
    return all(result.alpha == 0.05 for result in significance_results.values())


def _significance_star_count(p_value: float, alpha: float) -> int:
    """Star tier for one significant result, keyed to its own threshold.

    The historical 0.05 threshold retains its raw-p tiers independently of
    other comparisons. Other thresholds scale by orders of magnitude.
    """
    if alpha == 0.05:
        if p_value < 0.001:
            return 3
        if p_value < 0.01:
            return 2
        return 1
    if p_value < alpha / 100.0:
        return 3
    if p_value < alpha / 10.0:
        return 2
    return 1


def _distinct_alphas(
    significance_results: dict[tuple[str, str], "SignificanceResult"],
) -> list[float]:
    return sorted({result.alpha for result in significance_results.values()})


def _significance_legend_markdown(
    significance_results: dict[tuple[str, str], "SignificanceResult"],
) -> str:
    """Legend stating each tier's actual boundary for the alphas present."""
    if _all_default_alpha(significance_results):
        return _LEGACY_MD_LEGEND
    segments = []
    for alpha in _distinct_alphas(significance_results):
        tier2, tier3 = (0.01, 0.001) if alpha == 0.05 else (alpha / 10.0, alpha / 100.0)
        segments.append(
            f"alpha = {alpha:g}: \\* p < {alpha:g}, \\*\\* p < {tier2:g}, "
            f"\\*\\*\\* p < {tier3:g}"
        )
    return "; ".join(segments)


def _significance_legend_latex(
    significance_results: dict[tuple[str, str], "SignificanceResult"],
) -> str:
    """LaTeX legend stating each tier's actual boundary for the alphas present."""
    if _all_default_alpha(significance_results):
        return _LEGACY_LATEX_LEGEND
    segments = []
    for alpha in _distinct_alphas(significance_results):
        tier2, tier3 = (0.01, 0.001) if alpha == 0.05 else (alpha / 10.0, alpha / 100.0)
        segments.append(
            f"alpha = {alpha:g}: $^*$ $p < {alpha:g}$, $^{{**}}$ $p < {tier2:g}$, "
            f"$^{{***}}$ $p < {tier3:g}$"
        )
    return r"\footnotesize{" + "; ".join(segments) + "}"


def _get_significance_marker(
    name: str,
    best_name: str,
    significance_results: dict[tuple[str, str], "SignificanceResult"],
) -> str:
    """Get significance marker for comparison with best method."""
    if name == best_name:
        return ""

    # Find comparison result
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
    return _LATEX_STARS[stars]


def generate_markdown_table(
    results: dict[str, "AggregatedResults"],
    significance_results: dict[tuple[str, str], "SignificanceResult"] | None = None,
    metric: str = "squared_error",
    metric_label: str | None = None,
    lower_is_better: bool = True,
) -> str:
    """Generate a markdown table of results.

    Args:
        results: Dictionary mapping config name to AggregatedResults
        significance_results: Optional pairwise significance test results
        metric: Metric to display
        metric_label: Explicit display label, or the selected metric name by default
        lower_is_better: Whether lower metric values are better

    Returns:
        Markdown table as a string
    """
    _require_exact_str("metric", metric)
    if metric_label is None:
        metric_label = (
            "Error" if metric == "squared_error" else _escape_markdown_method_name(metric)
        )
    else:
        _require_exact_str("metric_label", metric_label)
    lower_is_better = _require_exact_bool("lower_is_better", lower_is_better)
    if significance_results is not None:
        _preflight_significance_results(significance_results)
    lines = []
    lines.append(f"| Method | {metric_label} (mean ± std) | Seeds |")
    lines.append("|--------|-------------------------|-------|")

    # Find best result
    summaries = _finite_table_summaries(results, metric)
    if lower_is_better:
        best_name = min(summaries.keys(), key=lambda k: summaries[k].mean)
    else:
        best_name = max(summaries.keys(), key=lambda k: summaries[k].mean)

    for name in results:
        summary = summaries[name]
        mean_str = f"{summary.mean:.4f}"
        std_str = f"{summary.std:.4f}"

        # Bold if best
        if name == best_name:
            value_str = f"**{mean_str}** ± {std_str}"
        else:
            value_str = f"{mean_str} ± {std_str}"

        # Add significance marker if provided
        if significance_results:
            sig_marker = _get_md_significance_marker(name, best_name, significance_results)
            value_str += sig_marker

        escaped_name = _escape_markdown_method_name(name)
        lines.append(f"| {escaped_name} | {value_str} | {summary.n_seeds} |")

    if significance_results:
        lines.append("")
        lines.append(_significance_legend_markdown(significance_results))

    return "\n".join(lines)


def _get_md_significance_marker(
    name: str,
    best_name: str,
    significance_results: dict[tuple[str, str], "SignificanceResult"],
) -> str:
    """Get significance marker for markdown."""
    if name == best_name:
        return ""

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
    return " " + "*" * stars


def generate_significance_table(
    significance_results: dict[tuple[str, str], "SignificanceResult"],
    format: str = "latex",
) -> str:
    """Generate a table of pairwise significance results.

    Args:
        significance_results: Pairwise significance test results
        format: Output format ("latex" or "markdown")

    Returns:
        Formatted table as string
    """
    _require_exact_str("format", format)
    _preflight_significance_results(significance_results)
    if format == "latex":
        return _generate_significance_latex(significance_results)
    if format == "markdown":
        return _generate_significance_markdown(significance_results)
    raise ValueError("format must be 'latex' or 'markdown'")


def _generate_significance_latex(
    significance_results: dict[tuple[str, str], "SignificanceResult"],
) -> str:
    """Generate LaTeX significance table."""
    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\caption{Pairwise Significance Tests}")
    lines.append(r"\begin{tabular}{llcccc}")
    lines.append(r"\toprule")
    lines.append(r"Method A & Method B & Statistic & p-value & Effect Size & Sig. \\")
    lines.append(r"\midrule")

    for (name_a, name_b), result in significance_results.items():
        sig_str = "Yes" if result.significant else "No"
        escaped_a = _escape_latex_method_name(name_a)
        escaped_b = _escape_latex_method_name(name_b)
        lines.append(
            rf"{escaped_a} & {escaped_b} & {result.statistic:.3f} & "
            rf"{result.p_value:.4f} & {result.effect_size:.3f} & {sig_str} \\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def _generate_significance_markdown(
    significance_results: dict[tuple[str, str], "SignificanceResult"],
) -> str:
    """Generate markdown significance table."""
    lines = []
    lines.append("| Method A | Method B | Statistic | p-value | Effect Size | Sig. |")
    lines.append("|----------|----------|-----------|---------|-------------|------|")

    for (name_a, name_b), result in significance_results.items():
        sig_str = "Yes" if result.significant else "No"
        escaped_a = _escape_markdown_method_name(name_a)
        escaped_b = _escape_markdown_method_name(name_b)
        lines.append(
            f"| {escaped_a} | {escaped_b} | {result.statistic:.3f} | "
            f"{result.p_value:.4f} | {result.effect_size:.3f} | {sig_str} |"
        )

    return "\n".join(lines)


def _preflight_report_artifact_targets(paths: list[Path]) -> None:
    """Refuse a report with a blocked artifact target before replacing any file.

    A report is a set of artifacts from one generation. If a later target
    (for example the markdown table) is a directory or another non-regular
    file, writing the earlier CSV/JSON/LaTeX artifacts first would leave a
    mixed-generation report on disk beside the stale blocked artifact.
    Symlinks stay allowed: the atomic writer replaces the link itself.
    """
    for path in paths:
        try:
            existing = path.lstat()
        except FileNotFoundError:
            continue
        if not (stat.S_ISREG(existing.st_mode) or stat.S_ISLNK(existing.st_mode)):
            raise ValueError(f"report artifact path is not a regular file: {path}")


def save_experiment_report(
    results: dict[str, "AggregatedResults"],
    output_dir: str | Path,
    experiment_name: str,
    significance_results: dict[tuple[str, str], "SignificanceResult"] | None = None,
    metric: str = "squared_error",
    lower_is_better: bool = True,
) -> dict[str, Path]:
    """Save a complete experiment report with all artifacts.

    Args:
        results: Dictionary mapping config name to AggregatedResults
        output_dir: Directory to save artifacts
        experiment_name: Name for the experiment (used in filenames)
        significance_results: Optional pairwise significance test results
        metric: Primary metric to report
        lower_is_better: Whether lower primary metric values are better

    Returns:
        Dictionary mapping artifact type to file path
    """
    _preflight_export_results(results, metric=metric)
    output_dir = _require_path(output_dir, name="output_dir")
    experiment_name = _require_filename_component(experiment_name)
    _require_exact_str("metric", metric)
    lower_is_better = _require_exact_bool("lower_is_better", lower_is_better)
    if significance_results is not None:
        _preflight_significance_results(significance_results)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{experiment_name}_summary.csv"
    json_path = output_dir / f"{experiment_name}_results.json"
    latex_path = output_dir / f"{experiment_name}_table.tex"
    md_path = output_dir / f"{experiment_name}_table.md"
    sig_latex_path = output_dir / f"{experiment_name}_significance.tex"
    sig_md_path = output_dir / f"{experiment_name}_significance.md"
    artifact_paths = [csv_path, json_path, latex_path, md_path]
    if significance_results:
        artifact_paths.extend([sig_latex_path, sig_md_path])
    # Refuse the whole report up front so a blocked later artifact cannot
    # leave a mixed-generation set behind.
    _preflight_report_artifact_targets(artifact_paths)

    # Generate every text payload before replacing any artifact, so a
    # rendering failure likewise leaves the previous report untouched.
    label = f"tab:{experiment_name}"
    if any(character in "\\%#$&{}~^" or character.isspace() for character in experiment_name):
        label = "tab:experiment-" + hashlib.sha256(experiment_name.encode("utf-8")).hexdigest()
    latex_content = _render_latex_table(
        results,
        significance_results=significance_results,
        metric=metric,
        caption=f"{_escape_latex_method_name(experiment_name)} Results",
        label=label,
        metric_label=None,
        lower_is_better=lower_is_better,
    )
    md_content = generate_markdown_table(
        results,
        significance_results=significance_results,
        metric=metric,
        lower_is_better=lower_is_better,
    )
    sig_latex = (
        generate_significance_table(significance_results, format="latex")
        if significance_results
        else None
    )
    sig_md = (
        generate_significance_table(significance_results, format="markdown")
        if significance_results
        else None
    )

    artifacts: dict[str, Path] = {}
    export_to_csv(results, csv_path, metric=metric)
    artifacts["summary_csv"] = csv_path
    export_to_json(results, json_path, include_timeseries=False)
    artifacts["json"] = json_path
    _write_text_atomically(latex_path, latex_content)
    artifacts["latex_table"] = latex_path
    _write_text_atomically(md_path, md_content)
    artifacts["markdown_table"] = md_path
    if sig_latex is not None and sig_md is not None:
        _write_text_atomically(sig_latex_path, sig_latex)
        artifacts["significance_latex"] = sig_latex_path
        _write_text_atomically(sig_md_path, sig_md)
        artifacts["significance_md"] = sig_md_path

    return artifacts


def results_to_dataframe(
    results: dict[str, "AggregatedResults"],
    metric: str = "squared_error",
) -> "pd.DataFrame":
    """Convert results to a pandas DataFrame.

    Requires pandas to be installed.

    Args:
        results: Dictionary mapping config name to AggregatedResults
        metric: Metric to include

    Returns:
        DataFrame with results
    """
    _require_exact_str("metric", metric)
    _preflight_export_results(results, metric=metric)
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required. Install with: pip install pandas")

    rows = []
    for name, agg in results.items():
        summary = agg.summary[metric]
        rows.append(
            {
                "method": name,
                "mean": summary.mean,
                "std": summary.std,
                "min": summary.min,
                "max": summary.max,
                "n_seeds": summary.n_seeds,
            }
        )

    return pd.DataFrame(rows)
