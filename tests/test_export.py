"""Machine-readable exports preserve finite measurements exactly and fail closed."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import stat
from collections.abc import Iterator
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import alberta_framework.utils.export as export_module
from alberta_framework.utils.experiments import AggregatedResults, MetricSummary
from alberta_framework.utils.export import (
    export_to_csv,
    export_to_json,
    generate_latex_table,
    generate_markdown_table,
    generate_significance_table,
    results_to_dataframe,
    save_experiment_report,
)
from alberta_framework.utils.statistics import SignificanceResult

pytestmark = pytest.mark.unit

_METRIC = "squared_error"
_ROUND_TRIP_VALUES = (
    1.0000000000000002,
    0.12345678901234566,
    1.785e-8,
    float.fromhex("0x0.0000000000001p-1022"),
)


def _constant_result(name: str, value: float = 1.0) -> AggregatedResults:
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


def _timeseries_result() -> AggregatedResults:
    series = np.asarray(
        [
            [_ROUND_TRIP_VALUES[0], _ROUND_TRIP_VALUES[2]],
            [_ROUND_TRIP_VALUES[1], _ROUND_TRIP_VALUES[3]],
        ],
        dtype=np.float64,
    )
    final_values = np.mean(series, axis=1)
    return AggregatedResults(
        config_name="trace",
        seeds=[17, 29],
        metric_arrays={_METRIC: series},
        summary={
            _METRIC: MetricSummary(
                mean=float(np.mean(final_values)),
                std=float(np.std(final_values, ddof=1)),
                min=float(np.min(final_values)),
                max=float(np.max(final_values)),
                n_seeds=2,
                values=final_values,
            )
        },
    )


def _result_with_nonfinite(surface: str, number: float) -> AggregatedResults:
    result = _constant_result("invalid")
    summary = result.summary[_METRIC]
    if surface == "summary":
        summary = summary._replace(mean=number)
        return result._replace(summary={_METRIC: summary})
    if surface == "values":
        summary = summary._replace(values=np.asarray([number], dtype=np.float64))
        return result._replace(summary={_METRIC: summary})
    if surface == "timeseries":
        return result._replace(metric_arrays={_METRIC: np.asarray([[number]], dtype=np.float64)})
    raise AssertionError(f"unknown test surface: {surface}")


def _preflight_invalid_results(case: str) -> dict[str, AggregatedResults]:
    result = _constant_result("invalid")
    summary = result.summary[_METRIC]

    if case == "empty_results":
        return {}
    if case == "duplicate_seeds":
        duplicate = _timeseries_result()._replace(seeds=[17, 17])
        return {"invalid": duplicate}
    if case == "empty_seeds":
        empty_summary = summary._replace(
            mean=0.0,
            min=0.0,
            max=0.0,
            n_seeds=0,
            values=np.empty((0,), dtype=np.float64),
        )
        result = result._replace(
            seeds=[],
            metric_arrays={_METRIC: np.empty((0, 1), dtype=np.float64)},
            summary={_METRIC: empty_summary},
        )
    elif case == "bool_seed":
        result = result._replace(seeds=[True])
    elif case == "numpy_integer_seed":
        result = result._replace(seeds=[np.int64(17)])
    elif case == "negative_seed":
        result = result._replace(seeds=[-1])
    elif case == "seed_above_uint32":
        result = result._replace(seeds=[1 << 32])
    elif case == "zero_seed_axis":
        result = result._replace(metric_arrays={_METRIC: np.empty((0, 1), dtype=np.float64)})
    elif case == "zero_step_axis":
        result = result._replace(metric_arrays={_METRIC: np.empty((1, 0), dtype=np.float64)})
    elif case == "metric_ndim":
        result = result._replace(metric_arrays={_METRIC: np.ones((1, 1, 1), dtype=np.float64)})
    elif case == "metric_row_count":
        result = result._replace(metric_arrays={_METRIC: np.ones((2, 1), dtype=np.float64)})
    elif case == "summary_values_ndim":
        bad_summary = summary._replace(values=np.ones((1, 1), dtype=np.float64))
        result = result._replace(summary={_METRIC: bad_summary})
    elif case == "summary_count":
        bad_summary = summary._replace(n_seeds=2)
        result = result._replace(summary={_METRIC: bad_summary})
    elif case == "summary_value_count":
        bad_summary = summary._replace(values=np.ones((2,), dtype=np.float64))
        result = result._replace(summary={_METRIC: bad_summary})
    elif case == "nonfinite_unselected_array":
        result = result._replace(
            metric_arrays={
                _METRIC: result.metric_arrays[_METRIC],
                "unselected": np.asarray([[math.nan]], dtype=np.float64),
            }
        )
    elif case == "nonfinite_unselected_summary":
        bad_summary = summary._replace(mean=math.inf)
        result = result._replace(summary={_METRIC: summary, "unselected": bad_summary})
    elif case == "empty_metric_arrays":
        result = result._replace(metric_arrays={})
    elif case == "empty_summary":
        result = result._replace(summary={})
    else:
        raise AssertionError(f"unknown preflight test case: {case}")

    return {"invalid": result}


def _export_mode(
    mode: str,
    results: dict[str, AggregatedResults],
    path: Path,
) -> None:
    if mode == "summary_csv":
        export_to_csv(results, path)
    elif mode == "timeseries_csv":
        export_to_csv(results, path, include_timeseries=True)
    elif mode == "json":
        export_to_json(results, path, include_timeseries=True)
    else:
        raise AssertionError(f"unknown export mode: {mode}")


@pytest.mark.parametrize("value", _ROUND_TRIP_VALUES)
def test_summary_csv_uses_shortest_binary64_round_trip(value: float, tmp_path: Path) -> None:
    path = tmp_path / "nested" / "summary.csv"
    export_to_csv({"candidate": _constant_result("candidate", value)}, path)

    with path.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))

    assert row["mean"] == repr(value)
    assert row["min"] == repr(value)
    assert row["max"] == repr(value)
    assert float(row["mean"]) == value


def test_timeseries_csv_round_trips_values_under_the_matching_seed_headers(
    tmp_path: Path,
) -> None:
    result = _timeseries_result()
    path = tmp_path / "timeseries.csv"
    export_to_csv({"trace": result}, path, include_timeseries=True)

    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert list(rows[0]) == ["step", "trace_seed17", "trace_seed29"]
    assert rows[0]["trace_seed17"] == repr(_ROUND_TRIP_VALUES[0])
    assert rows[0]["trace_seed29"] == repr(_ROUND_TRIP_VALUES[1])
    assert rows[1]["trace_seed17"] == repr(_ROUND_TRIP_VALUES[2])
    assert rows[1]["trace_seed29"] == repr(_ROUND_TRIP_VALUES[3])
    assert [[float(row["trace_seed17"]), float(row["trace_seed29"])] for row in rows] == [
        [_ROUND_TRIP_VALUES[0], _ROUND_TRIP_VALUES[1]],
        [_ROUND_TRIP_VALUES[2], _ROUND_TRIP_VALUES[3]],
    ]


@pytest.mark.parametrize("mode", ["summary_csv", "timeseries_csv", "json"])
def test_export_rejects_oversized_config_name_before_header_hang(
    mode: str,
    tmp_path: Path,
) -> None:
    name = "a" * 50_000
    result = _constant_result("placeholder")._replace(config_name=name)
    results = {name: result}
    suffix = "json" if mode == "json" else "csv"
    existing = tmp_path / f"existing.{suffix}"
    sentinel = "existing artifact\n"
    existing.write_text(sentinel, encoding="utf-8")

    with pytest.raises(ValueError, match="config name exceeds"):
        _export_mode(mode, results, existing)

    assert existing.read_text(encoding="utf-8") == sentinel


def test_timeseries_csv_accepts_max_config_name(tmp_path: Path) -> None:
    name = "a" * export_module._MAX_EXPORT_STRING_BYTES
    result = _constant_result("placeholder")._replace(config_name=name)
    path = tmp_path / "bounded.csv"
    export_to_csv({name: result}, path, include_timeseries=True)
    assert path.is_file()
    with path.open(encoding="utf-8", newline="") as handle:
        assert next(csv.DictReader(handle))[f"{name}_seed17"] == "1.0"


def test_report_rejects_oversized_experiment_name_before_path_join(
    tmp_path: Path,
) -> None:
    results = {"candidate": _constant_result("candidate")}
    with pytest.raises(ValueError, match="experiment_name exceeds"):
        save_experiment_report(
            results,
            tmp_path,
            "a" * (export_module._MAX_EXPORT_FILENAME_BYTES + 1),
            metric=_METRIC,
        )
    assert list(tmp_path.iterdir()) == []


def test_json_round_trips_summary_values_and_timeseries(tmp_path: Path) -> None:
    results = {
        f"value_{index}": _constant_result(f"value_{index}", value)
        for index, value in enumerate(_ROUND_TRIP_VALUES)
    }
    path = tmp_path / "nested" / "results.json"
    export_to_json(results, path, include_timeseries=True)

    payload = json.loads(path.read_text(encoding="utf-8"))
    for name, result in results.items():
        exported = payload[name]
        summary = result.summary[_METRIC]
        assert exported["seeds"] == result.seeds
        assert exported["summary"][_METRIC] == {
            "mean": summary.mean,
            "std": summary.std,
            "min": summary.min,
            "max": summary.max,
            "n_seeds": summary.n_seeds,
            "values": summary.values.tolist(),
        }
        assert exported["timeseries"][_METRIC] == result.metric_arrays[_METRIC].tolist()


@pytest.mark.parametrize("number", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize(
    ("format_name", "surface", "include_timeseries"),
    [
        ("csv", "summary", False),
        ("csv", "values", False),
        ("csv", "timeseries", True),
        ("json", "summary", False),
        ("json", "values", False),
        ("json", "timeseries", True),
    ],
)
def test_nonfinite_export_rejects_before_any_destination_mutation(
    format_name: str,
    surface: str,
    include_timeseries: bool,
    number: float,
    tmp_path: Path,
) -> None:
    result = _result_with_nonfinite(surface, number)

    def export(path: Path) -> None:
        if format_name == "csv":
            export_to_csv(
                {"invalid": result},
                path,
                include_timeseries=include_timeseries,
            )
        else:
            export_to_json(
                {"invalid": result},
                path,
                include_timeseries=include_timeseries,
            )

    suffix = format_name
    existing = tmp_path / f"existing.{suffix}"
    sentinel = "existing artifact\n"
    existing.write_text(sentinel, encoding="utf-8")
    with pytest.raises(ValueError):
        export(existing)
    assert existing.read_text(encoding="utf-8") == sentinel

    absent = tmp_path / "not-created" / f"absent.{suffix}"
    with pytest.raises(ValueError):
        export(absent)
    assert not absent.exists()
    assert not absent.parent.exists()


@pytest.mark.parametrize("mode", ["summary_csv", "timeseries_csv", "json"])
@pytest.mark.parametrize(
    "case",
    [
        "empty_results",
        "duplicate_seeds",
        "empty_seeds",
        "bool_seed",
        "numpy_integer_seed",
        "negative_seed",
        "seed_above_uint32",
        "zero_seed_axis",
        "zero_step_axis",
        "metric_ndim",
        "metric_row_count",
        "summary_values_ndim",
        "summary_count",
        "summary_value_count",
        "nonfinite_unselected_array",
        "nonfinite_unselected_summary",
        "empty_metric_arrays",
        "empty_summary",
    ],
)
def test_shared_preflight_rejects_invalid_aggregate_before_filesystem_mutation(
    mode: str,
    case: str,
    tmp_path: Path,
) -> None:
    results = _preflight_invalid_results(case)
    suffix = "json" if mode == "json" else "csv"

    existing = tmp_path / f"existing.{suffix}"
    sentinel = "existing artifact\n"
    existing.write_text(sentinel, encoding="utf-8")
    with pytest.raises(ValueError):
        _export_mode(mode, results, existing)
    assert existing.read_text(encoding="utf-8") == sentinel

    absent = tmp_path / "not-created" / f"absent.{suffix}"
    with pytest.raises(ValueError):
        _export_mode(mode, results, absent)
    assert not absent.exists()
    assert not absent.parent.exists()


@pytest.mark.parametrize("include_timeseries", [False, True], ids=["summary", "timeseries"])
def test_csv_preflight_requires_requested_metric_in_every_aggregate(
    include_timeseries: bool,
    tmp_path: Path,
) -> None:
    valid = _constant_result("valid")
    missing = _constant_result("missing")
    if include_timeseries:
        missing = missing._replace(metric_arrays={"other": missing.metric_arrays[_METRIC]})
    else:
        missing = missing._replace(summary={"other": missing.summary[_METRIC]})
    results = {"valid": valid, "missing": missing}

    existing = tmp_path / "existing.csv"
    sentinel = "existing artifact\n"
    existing.write_text(sentinel, encoding="utf-8")
    with pytest.raises(ValueError, match="requested metric"):
        export_to_csv(
            results,
            existing,
            metric=_METRIC,
            include_timeseries=include_timeseries,
        )
    assert existing.read_text(encoding="utf-8") == sentinel

    absent = tmp_path / "not-created" / "absent.csv"
    with pytest.raises(ValueError, match="requested metric"):
        export_to_csv(
            results,
            absent,
            metric=_METRIC,
            include_timeseries=include_timeseries,
        )
    assert not absent.parent.exists()


@pytest.mark.parametrize("mode", ["json", "csv"])
def test_preflight_rejects_metric_surface_mismatch(mode: str, tmp_path: Path) -> None:
    valid = _constant_result("mismatch")
    mismatched = valid._replace(
        metric_arrays={**valid.metric_arrays, "extra": valid.metric_arrays[_METRIC]}
    )
    destination = tmp_path / f"mismatch.{mode}"

    with pytest.raises(ValueError, match="same metric names"):
        if mode == "json":
            export_to_json({"mismatch": mismatched}, destination, include_timeseries=True)
        else:
            export_to_csv({"mismatch": mismatched}, destination, metric=_METRIC)

    assert not destination.exists()


@pytest.mark.parametrize("mode", ["summary_csv", "timeseries_csv", "json"])
def test_preflight_rejects_summary_values_that_contradict_raw_traces(
    mode: str,
    tmp_path: Path,
) -> None:
    result = _timeseries_result()
    forged_values = np.asarray([1000.0, 2000.0], dtype=np.float64)
    forged_summary = MetricSummary(
        mean=float(np.mean(forged_values)),
        std=float(np.std(forged_values, ddof=1)),
        min=float(np.min(forged_values)),
        max=float(np.max(forged_values)),
        n_seeds=2,
        values=forged_values,
    )
    forged = result._replace(summary={_METRIC: forged_summary})
    destination = tmp_path / f"contradictory-{mode}"

    with pytest.raises(ValueError, match="raw metric trace"):
        _export_mode(mode, {"trace": forged}, destination)

    assert not destination.exists()


@pytest.mark.parametrize("case", ["empty_results", "zero_step_axis", "missing_metric"])
def test_report_preflight_rejects_before_output_directory_mutation(
    case: str,
    tmp_path: Path,
) -> None:
    if case == "missing_metric":
        valid = _constant_result("valid")
        missing = _constant_result("missing")._replace(summary={})
        results = {"valid": valid, "missing": missing}
    else:
        results = _preflight_invalid_results(case)

    absent = tmp_path / "absent-report"
    with pytest.raises(ValueError):
        save_experiment_report(results, absent, "invalid", metric=_METRIC)
    assert not absent.exists()

    existing = tmp_path / "existing-report"
    existing.mkdir()
    sentinel = existing / "keep.txt"
    sentinel.write_text("existing artifact\n", encoding="utf-8")
    with pytest.raises(ValueError):
        save_experiment_report(results, existing, "invalid", metric=_METRIC)
    assert sentinel.read_text(encoding="utf-8") == "existing artifact\n"
    assert list(existing.iterdir()) == [sentinel]


def test_report_preserves_higher_is_better_table_direction(tmp_path: Path) -> None:
    weak = _constant_result("weak", 0.2)
    strong = _constant_result("strong", 0.9)
    results = {
        name: result._replace(
            metric_arrays={"accuracy": result.metric_arrays[_METRIC]},
            summary={"accuracy": result.summary[_METRIC]},
        )
        for name, result in (("weak", weak), ("strong", strong))
    }

    artifacts = save_experiment_report(
        results,
        tmp_path,
        "accuracy_comparison",
        metric="accuracy",
        lower_is_better=False,
    )

    assert "| weak | 0.2000 ± 0.0000 |" in artifacts["markdown_table"].read_text()
    assert "| strong | **0.9000** ± 0.0000 |" in artifacts["markdown_table"].read_text()
    assert r"weak & 0.2000 $\pm$ 0.0000" in artifacts["latex_table"].read_text()
    assert r"strong & \textbf{0.9000} $\pm$ 0.0000" in artifacts[
        "latex_table"
    ].read_text()


@pytest.mark.parametrize("mode", ["summary_csv", "timeseries_csv", "json"])
def test_shared_preflight_accepts_uint32_seed_boundaries(mode: str, tmp_path: Path) -> None:
    result = _timeseries_result()._replace(seeds=[0, (1 << 32) - 1])
    suffix = "json" if mode == "json" else "csv"
    path = tmp_path / "nested" / f"valid.{suffix}"

    _export_mode(mode, {"trace": result}, path)

    assert path.is_file()
    if mode == "json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["trace"]["seeds"] == [0, (1 << 32) - 1]


def test_timeseries_csv_rejects_seed_row_misalignment_without_overwriting(
    tmp_path: Path,
) -> None:
    result = _timeseries_result()._replace(seeds=[17])
    path = tmp_path / "timeseries.csv"
    path.write_text("existing artifact\n", encoding="utf-8")

    with pytest.raises(ValueError, match="seed count"):
        export_to_csv({"trace": result}, path, include_timeseries=True)

    assert path.read_text(encoding="utf-8") == "existing artifact\n"


def test_timeseries_csv_rejects_duplicate_seed_headers_without_overwriting(
    tmp_path: Path,
) -> None:
    result = _timeseries_result()._replace(seeds=[17, 17])
    path = tmp_path / "timeseries.csv"
    path.write_text("existing artifact\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unique seeds"):
        export_to_csv({"trace": result}, path, include_timeseries=True)

    assert path.read_text(encoding="utf-8") == "existing artifact\n"


def test_atomic_publish_failure_preserves_destination_and_removes_temporary_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "summary.csv"
    path.write_text("existing artifact\n", encoding="utf-8")

    def reject_replace(source: os.PathLike[str], destination: os.PathLike[str]) -> None:
        raise OSError(f"cannot publish {source!s} to {destination!s}")

    monkeypatch.setattr(export_module.os, "replace", reject_replace)
    with pytest.raises(OSError, match="cannot publish"):
        export_to_csv({"candidate": _constant_result("candidate")}, path)

    assert path.read_text(encoding="utf-8") == "existing artifact\n"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("field", ["mean", "std"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_display_tables_reject_nonfinite_summaries(field: str, value: float) -> None:
    result = _constant_result("invalid")
    summary = result.summary[_METRIC]._replace(**{field: value})
    results = {"invalid": result._replace(summary={_METRIC: summary})}

    for render in (generate_latex_table, generate_markdown_table):
        with pytest.raises(ValueError, match="non-finite"):
            render(results)


@pytest.mark.parametrize("field", ["mean", "std"])
def test_display_tables_reject_float_subclass_without_calling_hook(field: str) -> None:
    calls = 0

    class InfiniteFloatWithFiniteCoercion(float):
        def __float__(self) -> float:
            nonlocal calls
            calls += 1
            return 0.0

    value = InfiniteFloatWithFiniteCoercion(math.inf)

    result = _constant_result("candidate", 1.0)
    summary = result.summary[_METRIC]._replace(**{field: value})
    results = {"candidate": result._replace(summary={_METRIC: summary})}

    for render in (generate_latex_table, generate_markdown_table):
        with pytest.raises(ValueError, match="non-canonical"):
            render(results)
    assert calls == 0


def test_display_tables_reject_empty_results() -> None:
    for render in (generate_latex_table, generate_markdown_table):
        with pytest.raises(ValueError, match="non-empty"):
            render({})


def test_display_only_tables_keep_four_decimal_presentation() -> None:
    results = {"candidate": _constant_result("candidate", 0.12345678901234566)}

    latex = generate_latex_table(results)
    markdown = generate_markdown_table(results)

    assert r"\textbf{0.1235} $\pm$ 0.0000" in latex
    assert "**0.1235** ± 0.0000" in markdown


def _named_significance(name_a: str, name_b: str) -> dict[tuple[str, str], SignificanceResult]:
    return {
        (name_a, name_b): SignificanceResult(
            test_name="paired_t_test",
            statistic=1.0,
            p_value=0.5,
            significant=False,
            alpha=0.05,
            effect_size=0.1,
            method_a=name_a,
            method_b=name_b,
        )
    }


@pytest.mark.parametrize(
    ("name", "display"),
    [
        ("A&B", r"A\&B"),
        ("100% baseline", r"100\% baseline"),
        ("cost $1", r"cost \$1"),
        ("candidate#1", r"candidate\#1"),
        ("candidate_v1", r"candidate\_v1"),
        ("{candidate}", r"\{candidate\}"),
        ("candidate~control", r"candidate\textasciitilde{}control"),
        ("candidate^2", r"candidate\textasciicircum{}2"),
        (r"candidate\control", r"candidate\textbackslash{}control"),
        ("candidate\ncontrol", "candidate control"),
        ("candidate\rcontrol", "candidate control"),
        ("candidate\r\ncontrol", "candidate control"),
        ("candidate\n\ncontrol", "candidate  control"),
        ("candidate\r\n\r\ncontrol", "candidate  control"),
        ("candidate&\r\ncontrol_1", r"candidate\& control\_1"),
        (
            r"\{A&B_100%}^~$#",
            r"\textbackslash{}\{A\&B\_100\%\}"
            r"\textasciicircum{}\textasciitilde{}\$\#",
        ),
    ],
)
def test_latex_tables_escape_method_name_text(name: str, display: str) -> None:
    summary = generate_latex_table({name: _constant_result(name)})
    significance = generate_significance_table(
        _named_significance(name, "control " + name),
        format="latex",
    )

    assert rf"{display} & \textbf{{1.0000}} $\pm$ 0.0000 & 1 \\" in summary.splitlines()
    assert (
        rf"{display} & control {display} & 1.000 & 0.5000 & 0.100 & No \\"
        in significance.splitlines()
    )


@pytest.mark.parametrize(
    ("name", "display"),
    [
        ("candidate | control", r"candidate \| control"),
        (r"candidate\control", r"candidate\\control"),
        (r"candidate\|control", r"candidate\\\|control"),
        ("candidate\ncontrol", "candidate<br>control"),
        ("candidate\rcontrol", "candidate<br>control"),
        ("candidate\r\ncontrol", "candidate<br>control"),
        ("candidate\\|\r\ncontrol", r"candidate\\\|<br>control"),
    ],
)
def test_markdown_tables_keep_method_name_in_one_cell(name: str, display: str) -> None:
    summary = generate_markdown_table({name: _constant_result(name)})
    significance = generate_significance_table(
        _named_significance(name, "control " + name),
        format="markdown",
    )

    assert f"| {display} | **1.0000** ± 0.0000 | 1 |" in summary.splitlines()
    assert (
        f"| {display} | control {display} | 1.000 | 0.5000 | 0.100 | No |"
        in significance.splitlines()
    )
    assert len(summary.splitlines()) == 3
    assert len(significance.splitlines()) == 3


@pytest.mark.parametrize(
    ("name", "latex_display"),
    [
        ("candidate", "candidate"),
        ("candidate_v1", r"candidate\_v1"),
        ("baseline-v2 (frozen)", "baseline-v2 (frozen)"),
    ],
)
def test_method_name_escaping_preserves_ordinary_table_rows(
    name: str,
    latex_display: str,
) -> None:
    results = {name: _constant_result(name)}
    significance = _named_significance(name, "control")

    assert (
        rf"{latex_display} & \textbf{{1.0000}} $\pm$ 0.0000 & 1 \\"
        in generate_latex_table(results).splitlines()
    )
    assert (
        f"| {name} | **1.0000** ± 0.0000 | 1 |"
        in generate_markdown_table(results).splitlines()
    )
    assert (
        rf"{latex_display} & control & 1.000 & 0.5000 & 0.100 & No \\"
        in generate_significance_table(significance, format="latex").splitlines()
    )
    assert (
        f"| {name} | control | 1.000 | 0.5000 | 0.100 | No |"
        in generate_significance_table(significance, format="markdown").splitlines()
    )


def test_method_name_escaping_preserves_latex_caption_and_label_interface() -> None:
    name = "A&B"
    caption = r"\textbf{Comparison} with 95\% confidence"
    label = "tab:comparison_v1"

    table = generate_latex_table(
        {name: _constant_result(name)},
        caption=caption,
        label=label,
    )

    assert r"\caption{" + caption + "}" in table
    assert r"\label{" + label + "}" in table


def test_report_escapes_method_names_without_changing_record_identity(tmp_path: Path) -> None:
    name = "A&B\\control | 100%\r\ncandidate"
    results = {name: _constant_result(name, 2.0), "control": _constant_result("control")}
    comparison = SignificanceResult(
        test_name="paired_t_test",
        statistic=1.0,
        p_value=0.01,
        significant=True,
        alpha=0.05,
        effect_size=0.1,
        method_a=name,
        method_b="control",
    )
    artifacts = save_experiment_report(
        results,
        tmp_path,
        "comparison",
        significance_results={(name, "control"): comparison},
    )

    latex_display = r"A\&B\textbackslash{}control | 100\% candidate"
    markdown_display = r"A&B\\control \| 100%<br>candidate"
    assert (
        rf"{latex_display} & 2.0000 $\pm$ 0.0000$^{{*}}$ & 1 \\"
        in artifacts["latex_table"].read_text(encoding="utf-8").splitlines()
    )
    assert (
        f"| {markdown_display} | 2.0000 ± 0.0000 * | 1 |"
        in artifacts["markdown_table"].read_text(encoding="utf-8").splitlines()
    )
    assert latex_display + " & control & " in artifacts["significance_latex"].read_text(
        encoding="utf-8"
    )
    assert "| " + markdown_display + " | control | " in artifacts["significance_md"].read_text(
        encoding="utf-8"
    )
    assert set(json.loads(artifacts["json"].read_text(encoding="utf-8"))) == {name, "control"}
    with artifacts["summary_csv"].open(encoding="utf-8", newline="") as handle:
        assert [row["config"] for row in csv.DictReader(handle)] == [name, "control"]
    assert results[name].config_name == name
    assert comparison.method_a == name


@pytest.mark.parametrize("value", [True, False, np.bool_(True), np.bool_(False)])
@pytest.mark.parametrize("field", ["mean", "std", "min", "max"])
def test_export_rejects_boolean_summary_statistics(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    result = _constant_result("candidate", 1.0)
    summary = result.summary[_METRIC]._replace(**{field: value})
    results = {"candidate": result._replace(summary={_METRIC: summary})}

    with pytest.raises(ValueError, match="refusing to export boolean as numeric measurement"):
        export_to_csv(results, tmp_path / "summary.csv")

    with pytest.raises(ValueError, match="refusing to export boolean as numeric measurement"):
        export_to_json(results, tmp_path / "summary.json")

    with pytest.raises(ValueError, match="refusing to export boolean as numeric measurement"):
        generate_latex_table(results)

    with pytest.raises(ValueError, match="refusing to export boolean as numeric measurement"):
        generate_markdown_table(results)


class TestCrossConfigFinalWindow:
    """Metric-ranked exports must not compare means over different horizons."""

    @staticmethod
    def _aggregate(name: str, n_steps: int, settled: float):
        from alberta_framework.core.optimizers import LMSState
        from alberta_framework.core.types import LearnerState
        from alberta_framework.utils import experiments as ex

        state = LearnerState(
            weights=jnp.zeros(1),
            bias=jnp.zeros(()),
            optimizer_state=LMSState(step_size=jnp.asarray(0.1)),
            step_count=jnp.asarray(0),
        )
        trace = [5.0] * (n_steps - n_steps // 2) + [settled] * (n_steps // 2)
        runs = [
            ex.SingleRunResult(
                config_name=name,
                seed=seed,
                metrics_history=[{"squared_error": float(v)} for v in trace],
                final_state=state,
            )
            for seed in (0, 1, 2, 3)
        ]
        return ex.aggregate_metrics(runs)

    def _unequal_results(self):
        return {
            "short": self._aggregate("short", 20, 0.10),
            "long": self._aggregate("long", 500, 0.11),
        }

    def test_tables_fail_closed_on_unequal_final_windows(self) -> None:
        results = self._unequal_results()
        with pytest.raises(ValueError, match="final steps"):
            generate_markdown_table(results, metric="squared_error")
        with pytest.raises(ValueError, match="final steps"):
            generate_latex_table(results, metric="squared_error")
        with pytest.raises(ValueError, match="final steps"):
            results_to_dataframe(results, metric="squared_error")

    def test_plot_bars_fails_closed_on_unequal_final_windows(self) -> None:
        pytest.importorskip("matplotlib")
        from alberta_framework.utils.visualization import plot_final_performance_bars

        with pytest.raises(ValueError, match="final steps"):
            plot_final_performance_bars(self._unequal_results(), metric="squared_error")

    def test_equal_windows_still_export(self) -> None:
        results = {
            "short": self._aggregate("short", 40, 0.10),
            "long": self._aggregate("long", 60, 0.11),
        }
        with pytest.raises(ValueError, match="final steps"):
            generate_markdown_table(results, metric="squared_error")
        equal = {
            "short": self._aggregate("short", 200, 0.10),
            "long": self._aggregate("long", 500, 0.11),
        }
        table = generate_markdown_table(equal, metric="squared_error")
        assert "short" in table and "long" in table


@pytest.mark.parametrize("scale", [1e308, 1e-200])
def test_exports_validate_finite_scaled_summary(tmp_path: Path, scale: float) -> None:
    values = np.asarray([scale, scale / 2], dtype=np.float64)
    scaled = values / scale
    summary = MetricSummary(
        mean=float(np.mean(scaled) * scale),
        std=float(np.std(scaled, ddof=1) * scale),
        min=float(values.min()),
        max=float(values.max()),
        n_seeds=2,
        values=values,
    )
    result = AggregatedResults(
        config_name="finite", seeds=[17, 29],
        metric_arrays={_METRIC: values.reshape(2, 1)},
        summary={_METRIC: summary},
    )
    results = {"finite": result}
    export_to_json(results, tmp_path / "finite.json")
    export_to_csv(results, tmp_path / "finite.csv")
    payload = json.loads((tmp_path / "finite.json").read_text())
    assert payload["finite"]["summary"][_METRIC]["std"] == summary.std
    assert payload["finite"]["summary"][_METRIC]["values"] == values.tolist()
    invalid = summary._replace(std=summary.std / 2)
    bad = result._replace(summary={_METRIC: invalid})
    with pytest.raises(ValueError, match="statistics do not match values"):
        export_to_json({"finite": bad}, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


@pytest.mark.parametrize("trace_seed", range(8))
def test_json_export_accepts_real_aggregate_metrics_output(trace_seed: int, tmp_path: Path) -> None:
    # aggregate_metrics reduces with _scaled_mean/_scaled_std; the export check
    # must accept its exact output, not only np.mean/np.std of the same trace.
    from alberta_framework.core.optimizers import LMSState
    from alberta_framework.core.types import LearnerState
    from alberta_framework.utils import experiments as ex

    state = LearnerState(
        weights=jnp.zeros(1),
        bias=jnp.zeros(()),
        optimizer_state=LMSState(step_size=jnp.asarray(0.1)),
        step_count=jnp.asarray(0),
    )
    rng = np.random.default_rng(trace_seed)
    runs = [
        ex.SingleRunResult(
            config_name="c",
            seed=seed,
            metrics_history=[{_METRIC: float(v)} for v in rng.random(150)],
            final_state=state,
        )
        for seed in range(4)
    ]
    output = tmp_path / "results.json"

    export_to_json({"c": ex.aggregate_metrics(runs)}, output)

    assert output.is_file()


@pytest.mark.parametrize(
    ("experiment", "caption"),
    [
        ("trial_1", r"trial\_1"),
        ("trial%1", r"trial\%1"),
        ("trial{1}", r"trial\{1\}"),
        ("trial1", "trial1"),
        ("t_" * 100, r"t\_" * 100),
    ],
)
def test_report_caption_treats_experiment_name_as_text(
    tmp_path: Path, experiment: str, caption: str
) -> None:
    paths = save_experiment_report({"learner": _constant_result("learner")}, tmp_path, experiment)
    latex = paths["latex_table"].read_text()
    assert r"\caption{" + caption + " Results}" in latex
    if experiment in {"trial_1", "trial1", "t_" * 100}:
        assert r"\label{tab:" + experiment + "}" in latex
    else:
        assert (
            r"\label{tab:experiment-" + hashlib.sha256(experiment.encode("utf-8")).hexdigest() + "}"
            in latex
        )
    assert json.loads(paths["json"].read_text())["learner"]["summary"][_METRIC]["mean"] == 1.0


@pytest.mark.parametrize(
    ("metric", "markdown_label", "latex_label"),
    [
        ("accuracy", "accuracy", "accuracy"),
        ("reward", "reward", "reward"),
        ("score_rate|heldout", r"score_rate\|heldout", r"score\_rate|heldout"),
        ("squared_error", "Error", "Error"),
        ("x_" * 128, "x_" * 128, r"x\_" * 128),
    ],
)
def test_report_tables_name_the_selected_metric(
    tmp_path: Path, metric: str, markdown_label: str, latex_label: str
) -> None:
    original = _constant_result("learner", 0.75)
    result = original._replace(
        metric_arrays={metric: original.metric_arrays[_METRIC]},
        summary={metric: original.summary[_METRIC]},
    )
    paths = save_experiment_report({"learner": result}, tmp_path, "trial1", metric=metric)
    assert paths["markdown_table"].read_text().splitlines()[0] == (
        f"| Method | {markdown_label} (mean \u00b1 std) | Seeds |"
    )
    assert "Method & " + latex_label + " & Seeds" in paths["latex_table"].read_text()
    saved = json.loads(paths["json"].read_text())["learner"]["summary"]
    assert set(saved) == {metric}
    assert saved[metric]["mean"] == 0.75


def test_selected_metric_default_preserves_explicit_display_labels() -> None:
    original = _constant_result("learner", 0.75)
    result = original._replace(
        metric_arrays={"accuracy": original.metric_arrays[_METRIC]},
        summary={"accuracy": original.summary[_METRIC]},
    )
    raw_latex = r"\textbf{Accuracy}"
    latex = generate_latex_table({"learner": result}, metric="accuracy", metric_label=raw_latex)
    assert "Method & " + raw_latex + " & Seeds" in latex
    markdown = generate_markdown_table(
        {"learner": result}, metric="accuracy", metric_label="Custom accuracy"
    )
    assert markdown.splitlines()[0] == "| Method | Custom accuracy (mean \u00b1 std) | Seeds |"


@pytest.fixture(params=[0o022, 0o027], ids=["umask022", "umask027"])
def process_umask(request: pytest.FixtureRequest) -> Iterator[int]:
    if os.name != "posix":
        pytest.skip("exact umask permission bits require POSIX")
    umask = int(request.param)
    previous = os.umask(umask)
    try:
        yield umask
    finally:
        os.umask(previous)


def _file_mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_report_artifacts_take_the_process_umask(tmp_path: Path, process_umask: int) -> None:
    control = tmp_path / "control.txt"
    control.write_text("plain write\n", encoding="utf-8")
    expected = 0o666 & ~process_umask
    assert _file_mode(control) == expected

    results = {
        "control": _constant_result("control", 0.75),
        "learner": _constant_result("learner", 0.5),
    }
    comparison = SignificanceResult(
        test_name="paired_t_test",
        statistic=1.0,
        p_value=0.01,
        significant=True,
        alpha=0.05,
        effect_size=0.1,
        method_a="learner",
        method_b="control",
    )
    artifacts = save_experiment_report(
        results,
        tmp_path / "report",
        "trial1",
        metric=_METRIC,
        significance_results={("learner", "control"): comparison},
    )

    assert set(artifacts) == {
        "summary_csv",
        "json",
        "latex_table",
        "markdown_table",
        "significance_latex",
        "significance_md",
    }
    assert {kind: oct(_file_mode(path)) for kind, path in artifacts.items()} == {
        kind: oct(expected) for kind in artifacts
    }
    assert sorted(path.name for path in (tmp_path / "report").iterdir()) == sorted(
        path.name for path in artifacts.values()
    )


@pytest.mark.parametrize("mode", ["summary_csv", "timeseries_csv", "json"])
@pytest.mark.parametrize("existing_mode", [0o644, 0o600])
def test_export_replacement_respects_existing_permissions(
    mode: str, tmp_path: Path, process_umask: int, existing_mode: int
) -> None:
    suffix = "json" if mode == "json" else "csv"
    existing = tmp_path / f"existing.{suffix}"
    existing.write_text("old\n", encoding="utf-8")
    existing.chmod(existing_mode)

    _export_mode(mode, {"trace": _timeseries_result()}, existing)

    assert existing.read_text(encoding="utf-8") != "old\n"
    assert _file_mode(existing) == 0o666 & ~process_umask & existing_mode
    assert [path.name for path in tmp_path.iterdir()] == [existing.name]


def test_significance_stars_survive_subnormal_alpha() -> None:
    """A zero p-value is below alpha/100 even when that tier underflows."""
    alpha = float.fromhex("0x0.0000000000001p-1022")
    significance = {
        ("candidate", "control"): SignificanceResult(
            test_name="t_test",
            statistic=5.0,
            p_value=0.0,
            significant=True,
            alpha=alpha,
            effect_size=2.0,
            method_a="candidate",
            method_b="control",
        )
    }
    markdown = generate_markdown_table(
        {
            "candidate": _constant_result("candidate", 1.0),
            "control": _constant_result("control", 0.0),
        },
        significance_results=significance,
    )
    candidate_row = next(line for line in markdown.splitlines() if "candidate" in line)
    assert " *** |" in candidate_row
