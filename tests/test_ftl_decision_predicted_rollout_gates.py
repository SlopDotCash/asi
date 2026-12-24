"""Predicted-rollout and decision-metric exactness gates for FTL decision fidelity."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.evaluation.ftl_decision_fidelity import (
    BootstrapEstimate,
    ConditionAggregate,
    DecisionFidelityConfig,
    DecisionMetrics,
    PairedComparison,
    PredictedRollouts,
    _decision_metrics,
    precompute_decision_probes,
)

pytestmark = pytest.mark.unit


def _rollouts(
    *,
    next_observations: np.ndarray | None = None,
    rewards: np.ndarray | None = None,
    returns: np.ndarray | None = None,
) -> PredictedRollouts:
    rewards_array = (
        np.array([[[-1.0, -2.0], [0.0, -0.5]], [[-3.0, 0.0], [-1.0, -1.0]]])
        if rewards is None
        else rewards
    )
    return PredictedRollouts(
        next_observations=(
            np.zeros((2, 2, 2, 1), dtype=np.float64)
            if next_observations is None
            else next_observations
        ),
        rewards=rewards_array,
        returns=rewards_array.sum(axis=2) if returns is None else returns,
    )


def test_valid_predicted_rollouts_are_accepted() -> None:
    rollouts = _rollouts()
    assert rollouts.returns.shape == (2, 2)
    assert np.array_equal(rollouts.returns, rollouts.rewards.sum(axis=2))


@pytest.mark.parametrize("field", ["next_observations", "rewards", "returns"])
def test_predicted_rollouts_refuse_non_finite_arrays(field: str) -> None:
    arrays = {
        "next_observations": np.zeros((2, 2, 2, 1), dtype=np.float64),
        "rewards": np.zeros((2, 2, 2), dtype=np.float64),
        "returns": np.zeros((2, 2), dtype=np.float64),
    }
    arrays[field].flat[0] = np.inf if field == "rewards" else np.nan
    with pytest.raises(ValueError, match="must contain only finite values"):
        PredictedRollouts(**arrays)  # type: ignore[arg-type]


def test_predicted_rollouts_refuse_returns_inconsistent_with_rewards() -> None:
    with pytest.raises(ValueError, match="returns must exactly equal"):
        _rollouts(returns=np.array([[100.0, 0.0], [0.0, 0.0]]))


def test_predicted_rollouts_refuse_empty_schedule() -> None:
    with pytest.raises(ValueError, match="non-empty probe/menu schedule"):
        PredictedRollouts(
            next_observations=np.zeros((0, 2, 2, 1), dtype=np.float64),
            rewards=np.zeros((0, 2, 2), dtype=np.float64),
            returns=np.zeros((0, 2), dtype=np.float64),
        )


def _metrics(**overrides: float) -> DecisionMetrics:
    values = {
        "normalized_regret": 0.1,
        "domain_a_normalized_regret": 0.1,
        "domain_b_normalized_regret": 0.1,
        "oracle_pick_rate": 0.9,
        "reward_mae": 0.05,
        "return_mae": 0.05,
        "normalized_return_mae": 0.05,
    }
    values.update(overrides)
    return DecisionMetrics(condition="oracle", **values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field",
    ["reward_mae", "return_mae", "normalized_return_mae"],
)
def test_decision_metrics_refuse_negative_mean_absolute_errors(field: str) -> None:
    with pytest.raises(ValueError, match="must be non-negative"):
        _metrics(**{field: -1.0})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("normalized_regret", 2.0),
        ("domain_a_normalized_regret", -0.1),
        ("domain_b_normalized_regret", 1.5),
        ("oracle_pick_rate", 1.5),
    ],
)
def test_decision_metrics_refuse_unit_fields_outside_unit_interval(
    field: str, value: float
) -> None:
    with pytest.raises(ValueError, match=r"must lie in \[0, 1\]"):
        _metrics(**{field: value})


def test_decision_metrics_accept_unit_boundaries_and_zero_errors() -> None:
    metrics = _metrics(
        normalized_regret=0.0,
        domain_a_normalized_regret=1.0,
        oracle_pick_rate=1.0,
        reward_mae=0.0,
    )
    assert metrics.normalized_regret == 0.0
    assert metrics.reward_mae == 0.0


class _FacadeEstimate(BootstrapEstimate):
    """A subclass that skips the exact record validation."""

    def __post_init__(self) -> None:
        return None


def _facade_estimate() -> _FacadeEstimate:
    return _FacadeEstimate(
        estimate=float("nan"),
        lower=0.0,
        upper=1.0,
        confidence_level=0.95,
        resamples=100,
        sample_size=10,
    )


def test_condition_aggregate_refuses_bootstrap_estimate_subclass() -> None:
    facade = _facade_estimate()
    with pytest.raises(ValueError, match="must be a BootstrapEstimate"):
        ConditionAggregate(
            condition="oracle",
            normalized_regret=facade,  # type: ignore[arg-type]
            domain_a_normalized_regret=facade,  # type: ignore[arg-type]
            domain_b_normalized_regret=facade,  # type: ignore[arg-type]
            oracle_pick_rate=facade,  # type: ignore[arg-type]
            reward_mae=facade,  # type: ignore[arg-type]
            return_mae=facade,  # type: ignore[arg-type]
            normalized_return_mae=facade,  # type: ignore[arg-type]
        )


def test_paired_comparison_refuses_bootstrap_estimate_subclass() -> None:
    with pytest.raises(ValueError, match="must be a BootstrapEstimate"):
        PairedComparison(
            name="comparison",
            definition="left minus right",
            estimate=_facade_estimate(),  # type: ignore[arg-type]
        )


def test_decision_metrics_refuse_broadcastable_schedule_mismatch() -> None:
    config = DecisionFidelityConfig(
        phase_steps=16,
        horizon=3,
        probes_per_domain=2,
        projection_dim=4,
        bins=4,
        bootstrap_resamples=1_000,
    )
    probes = precompute_decision_probes(config, seed=3)
    menu_count = probes.true_returns.shape[1]
    horizon = probes.true_rewards.shape[2]
    single_probe_rewards = np.zeros((1, menu_count, horizon), dtype=np.float64)
    predicted = PredictedRollouts(
        next_observations=np.zeros((1, menu_count, horizon, 1), dtype=np.float64),
        rewards=single_probe_rewards,
        returns=single_probe_rewards.sum(axis=2),
    )
    with pytest.raises(ValueError, match="do not match the probe schedule"):
        _decision_metrics("broadcast_facade", probes, predicted)
