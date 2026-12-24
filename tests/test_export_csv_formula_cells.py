"""Config names that look like spreadsheet formulas stay text in CSV exports."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from alberta_framework.utils.experiments import AggregatedResults, MetricSummary
from alberta_framework.utils.export import export_to_csv

_METRIC = "squared_error"


def _result(name: str) -> AggregatedResults:
    values = np.asarray([1.0], dtype=np.float64)
    return AggregatedResults(
        config_name=name,
        seeds=[17],
        metric_arrays={_METRIC: values.reshape(1, 1)},
        summary={
            _METRIC: MetricSummary(
                mean=1.0, std=0.0, min=1.0, max=1.0, n_seeds=1, values=values
            )
        },
    )


def test_formula_like_config_names_are_text_cells(tmp_path: Path) -> None:
    for index, name in enumerate(("=2+5", "+2+5", "-2+5", "@SUM(A1:A2)", "  =2+5")):
        path = tmp_path / f"summary-{index}.csv"
        export_to_csv({name: _result(name)}, path)
        rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
        assert rows[1][0] == "'" + name
    path = tmp_path / "plain.csv"
    export_to_csv({"candidate": _result("candidate")}, path)
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    assert rows[1][0] == "candidate"


def test_formula_like_timeseries_header_is_a_text_cell(tmp_path: Path):
    path = tmp_path / "timeseries.csv"
    export_to_csv({"=trace": _result("=trace")}, path, include_timeseries=True)
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    assert rows[0][1] == "'=trace_seed17"
