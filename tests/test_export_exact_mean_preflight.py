"""Export preflight must accept exact (compensated) means, not just lossy ones."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from alberta_framework.utils.experiments import AggregatedResults, MetricSummary
from alberta_framework.utils.export import export_to_csv

pytestmark = pytest.mark.unit

_METRIC = "squared_error"
_EXACT_THIRD = float(Fraction(1, 3))


def test_export_accepts_exact_per_seed_final_value(tmp_path: Path) -> None:
    """The exact mean of a cancelling trace is 1/3; plain/scaled means give 0."""
    trace = np.asarray([[1e16, 1.0, -1e16]], dtype=np.float64)
    values = np.asarray([_EXACT_THIRD], dtype=np.float64)
    result = AggregatedResults(
        config_name="cfg",
        seeds=[17],
        metric_arrays={_METRIC: trace},
        summary={
            _METRIC: MetricSummary(
                mean=_EXACT_THIRD,
                std=0.0,
                min=_EXACT_THIRD,
                max=_EXACT_THIRD,
                n_seeds=1,
                values=values,
            )
        },
    )
    export_to_csv({"cfg": result}, tmp_path / "out.csv")


def test_export_accepts_exact_summary_mean_across_seeds(tmp_path: Path) -> None:
    seed_values = np.asarray([1e16, 1.0, -1e16], dtype=np.float64)
    result = AggregatedResults(
        config_name="cfg",
        seeds=[1, 2, 3],
        metric_arrays={_METRIC: seed_values.reshape(3, 1)},
        summary={
            _METRIC: MetricSummary(
                mean=_EXACT_THIRD,
                std=float(np.std(seed_values, ddof=1)),
                min=-1e16,
                max=1e16,
                n_seeds=3,
                values=seed_values,
            )
        },
    )
    export_to_csv({"cfg": result}, tmp_path / "out.csv")


def test_export_still_rejects_wrong_mean(tmp_path: Path) -> None:
    values = np.asarray([1.0, 2.0, 3.0], dtype=np.float64)
    result = AggregatedResults(
        config_name="cfg",
        seeds=[1, 2, 3],
        metric_arrays={_METRIC: values.reshape(3, 1)},
        summary={
            _METRIC: MetricSummary(
                mean=2.5,
                std=1.0,
                min=1.0,
                max=3.0,
                n_seeds=3,
                values=values,
            )
        },
    )
    with pytest.raises(ValueError, match="statistics do not match values"):
        export_to_csv({"cfg": result}, tmp_path / "bad.csv")
