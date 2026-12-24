"""NaN must not slip into AggregateEvidence recovery-step evidence.

``mean_recurrence_recovery_steps`` is gated with the non-finite-tolerant
``real_number`` because ``+inf`` is the designed no-recovery sentinel. The
follow-up range check used only ``< 0.0`` and ``== -inf`` comparisons, both
of which are False for NaN, so a NaN mean was credited into a record whose
``all_values_finite`` flag is simultaneously required to be True.
"""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.evaluation.continual_multiagent import (
    AggregateEvidence,
    BootstrapInterval,
)

pytestmark = pytest.mark.unit


def _interval(estimate: float = 0.1) -> BootstrapInterval:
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
        "reward_uplift_interval": _interval(),
        "partner_uplift": 0.05,
        "partner_uplift_interval": _interval(0.05),
        "joint_adaptive_phase_rewards": np.zeros(3, dtype=np.float64),
        "joint_adaptive_performance_matrix": np.zeros((3, 2), dtype=np.float64),
        "recurrent_a_probe_reward": 0.0,
        "mean_forgetting": 0.0,
        "max_forgetting": 0.0,
        "mean_interference_forgetting": 0.0,
        "recurrence_recovery_fraction": 1.0,
        "mean_recurrence_recovery_steps": 0.0,
        "mean_stability_gap": 0.0,
        "maximum_update_latency_ms": 1.0,
        "state_scalars": 4,
        "state_bytes": 16,
        "action_scalars_per_step": 2,
        "budgets_identical": True,
        "all_values_finite": True,
    }
    payload.update(overrides)
    return AggregateEvidence(**payload)  # type: ignore[arg-type]


def test_mean_recurrence_recovery_steps_refuses_nan() -> None:
    with pytest.raises(
        ValueError, match="mean_recurrence_recovery_steps must be nonnegative"
    ):
        _legal(mean_recurrence_recovery_steps=float("nan"))


def test_mean_recurrence_recovery_steps_keeps_sentinel_and_controls() -> None:
    unrecovered = _legal(mean_recurrence_recovery_steps=float("inf"))
    assert unrecovered.mean_recurrence_recovery_steps == float("inf")
    assert _legal(mean_recurrence_recovery_steps=3.5).mean_recurrence_recovery_steps == 3.5
    with pytest.raises(
        ValueError, match="mean_recurrence_recovery_steps must be nonnegative"
    ):
        _legal(mean_recurrence_recovery_steps=-1.0)
    with pytest.raises(
        ValueError, match="mean_recurrence_recovery_steps must be nonnegative"
    ):
        _legal(mean_recurrence_recovery_steps=float("-inf"))
