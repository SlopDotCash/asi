"""Aggregate means keep residuals beside cancelling large samples."""

import pytest

from alberta_framework.core.learners import LinearLearner
from alberta_framework.utils.experiments import SingleRunResult, aggregate_metrics

pytestmark = pytest.mark.unit


def _run(seed: int, values: list[float]) -> SingleRunResult:
    return SingleRunResult(
        config_name="candidate",
        seed=seed,
        metrics_history=[{"reward": value} for value in values],
        final_state=LinearLearner().init(2),
    )


def test_aggregate_metrics_preserves_cancelling_residual() -> None:
    result = aggregate_metrics([_run(0, [1e16, 1.0, -1e16])])
    summary = result.summary["reward"]
    assert float(summary.values[0]) == pytest.approx(1.0 / 3.0)
    assert summary.mean == pytest.approx(1.0 / 3.0)


def test_aggregate_metrics_mean_still_avoids_overflow() -> None:
    result = aggregate_metrics(
        [_run(0, [1e308, 1e308]), _run(1, [1e308, 1e308])]
    )
    assert result.summary["reward"].mean == 1e308
