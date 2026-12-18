"""Recovery fraction and mean recovery steps must agree in aggregate evidence."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.evaluation.continual_multiagent import (
    AggregateEvidence,
    BootstrapInterval,
)

pytestmark = pytest.mark.unit


def _interval(estimate: float) -> BootstrapInterval:
    return BootstrapInterval(
        estimate=estimate,
        lower=0.0,
        upper=0.2,
        confidence_level=0.95,
        resamples=10,
        sample_size=2,
    )


def _legal(**overrides: object) -> AggregateEvidence:
    payload: dict[str, object] = {
        "seeds": (1, 2),
        "frozen_prequential_reward": 0.1,
        "learner_only_prequential_reward": 0.2,
        "joint_adaptive_prequential_reward": 0.3,
        "reward_uplift_over_frozen": 0.1,
        "reward_uplift_interval": _interval(0.1),
        "partner_uplift": 0.05,
        "partner_uplift_interval": _interval(0.05),
        "joint_adaptive_phase_rewards": np.zeros(3, dtype=np.float64),
        "joint_adaptive_performance_matrix": np.zeros((3, 2), dtype=np.float64),
        "recurrent_a_probe_reward": 0.0,
        "mean_forgetting": 0.0,
        "max_forgetting": 0.0,
        "mean_interference_forgetting": 0.0,
        "recurrence_recovery_fraction": 0.5,
        "mean_recurrence_recovery_steps": 4.0,
        "mean_stability_gap": 0.0,
        "maximum_update_latency_ms": 1.0,
        "state_scalars": 10,
        "state_bytes": 48,
        "action_scalars_per_step": 2,
        "budgets_identical": True,
        "all_values_finite": True,
    }
    payload.update(overrides)
    return AggregateEvidence(**payload)  # type: ignore[arg-type]


def test_producer_shaped_recovery_evidence_is_accepted() -> None:
    assert _legal().recurrence_recovery_fraction == 0.5
    none_recovered = _legal(
        recurrence_recovery_fraction=0.0,
        mean_recurrence_recovery_steps=float("inf"),
    )
    assert none_recovered.mean_recurrence_recovery_steps == float("inf")


def test_off_grid_recovery_fraction_is_refused() -> None:
    # Two seeds can only produce fractions 0.0, 0.5, and 1.0.
    with pytest.raises(ValueError, match="recovered count over seeds"):
        _legal(recurrence_recovery_fraction=0.25)


def test_recovery_fraction_must_agree_with_infinite_sentinel() -> None:
    with pytest.raises(ValueError, match="infinite exactly when"):
        _legal(
            recurrence_recovery_fraction=0.0,
            mean_recurrence_recovery_steps=4.0,
        )
    with pytest.raises(ValueError, match="infinite exactly when"):
        _legal(mean_recurrence_recovery_steps=float("inf"))
