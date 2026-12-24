"""aggregate_metrics must revalidate mutable metrics histories at entry."""

import pytest

from alberta_framework.core.learners import LinearLearner
from alberta_framework.utils.experiments import SingleRunResult, aggregate_metrics


def _run() -> SingleRunResult:
    return SingleRunResult(
        config_name="fixture",
        seed=0,
        metrics_history=[{"squared_error": 0.25}, {"squared_error": 0.5}],
        final_state=LinearLearner().init(2),
    )


@pytest.mark.parametrize(
    "mutated",
    [True, 1.0 + 2.0j, "0.25", float("inf"), float("nan"), 10**400],
)
def test_aggregate_rejects_history_mutated_after_construction(mutated: object) -> None:
    run = _run()
    # SingleRunResult validated the history at construction, but the stored
    # list/dicts stay mutable; aggregation must not coerce the new value
    # (bool -> 1.0, complex -> real part) or leak a bare TypeError.
    run.metrics_history[0]["squared_error"] = mutated  # type: ignore[assignment]
    with pytest.raises(ValueError):
        aggregate_metrics([run])


def test_aggregate_rejects_key_drift_mutated_after_construction() -> None:
    run = _run()
    run.metrics_history[1] = {"other_metric": 0.5}
    with pytest.raises(ValueError, match="same metric keys"):
        aggregate_metrics([run])


def test_aggregate_accepts_valid_history() -> None:
    aggregated = aggregate_metrics([_run()])
    assert aggregated.config_name == "fixture"
    assert aggregated.summary["squared_error"].mean == pytest.approx(0.375)
