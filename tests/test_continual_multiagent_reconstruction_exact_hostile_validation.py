"""Hostile negative-zero respelling against multiagent reconstruction bindings.

``ConditionResult`` binds its summaries to the primitive arrays by
recomputation: phase means against ``online_rewards``, summary scalars
and per-task vectors against ``performance_matrix``, and interference
against the probe matrix.  Those bindings compared with plain ``==`` /
``np.array_equal``, under which ``-0.0`` respells ``+0.0`` freely, so a
respelled record validated, was stored, and serialized to different
artifact payload bytes (``-0.0`` versus ``0.0``) for identical
evidence.  Genuine producer values recompute bit-for-bit, sign
included, so the bindings now compare the zero sign as well.  The
aggregate probe/interval bindings get the same treatment: they bind
claimed scalars to the stored matrix/interval values exactly.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from alberta_framework.evaluation.continual_multiagent import (
    AggregateEvidence,
    BootstrapInterval,
    ConditionResult,
    ControllerBudget,
    TimingMetrics,
)
from alberta_framework.utils.metrics import summarize_continual_learning

pytestmark = pytest.mark.unit


def _genuine_condition_kwargs() -> dict[str, object]:
    rewards = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    performance = np.array([[0.5, 0.25]] * 3, dtype=np.float64)
    summary = summarize_continual_learning(performance, [0, 1], rewards, 0.0)
    return {
        "seed": 0,
        "condition": "joint_adaptive",
        "learning_mask": (True, True),
        "online_rewards": rewards,
        "phase_mean_rewards": np.mean(rewards.reshape(3, 2), axis=1),
        "performance_matrix": performance,
        "summary": summary,
        "recovery_lengths": np.array([0, 0], dtype=np.int64),
        "recurrence_recovery_steps": 0,
        "interference_forgetting": 0.0,
        "controller_budget": ControllerBudget(8, 64, 2),
        "timing": TimingMetrics(1.0, 0.5, 0.25, 0.75),
    }


def _genuine_aggregate_kwargs() -> dict[str, object]:
    return {
        "seeds": (0,),
        "frozen_prequential_reward": 0.5,
        "learner_only_prequential_reward": 0.75,
        "joint_adaptive_prequential_reward": 1.0,
        "reward_uplift_over_frozen": 0.0,
        "reward_uplift_interval": BootstrapInterval(
            estimate=0.0,
            lower=-0.5,
            upper=0.5,
            confidence_level=0.95,
            resamples=100,
            sample_size=1,
        ),
        "partner_uplift": 0.5,
        "partner_uplift_interval": BootstrapInterval(
            estimate=0.5,
            lower=0.0,
            upper=1.0,
            confidence_level=0.95,
            resamples=100,
            sample_size=1,
        ),
        "joint_adaptive_phase_rewards": np.array([0.0, 0.5, 0.0], dtype=np.float64),
        "joint_adaptive_performance_matrix": np.array(
            [[0.5, 0.25], [0.5, 0.25], [0.0, 0.25]], dtype=np.float64
        ),
        "recurrent_a_probe_reward": 0.0,
        "mean_forgetting": 0.0,
        "max_forgetting": 0.0,
        "mean_interference_forgetting": 0.0,
        "recurrence_recovery_fraction": 1.0,
        "mean_recurrence_recovery_steps": 0.0,
        "mean_stability_gap": 0.0,
        "maximum_update_latency_ms": 0.75,
        "state_scalars": 8,
        "state_bytes": 64,
        "action_scalars_per_step": 2,
        "budgets_identical": True,
        "all_values_finite": True,
    }


def test_genuine_condition_result_still_validates() -> None:
    result = ConditionResult(**_genuine_condition_kwargs())  # type: ignore[arg-type]
    assert result.phase_mean_rewards[0] == 0.0


def test_phase_mean_negative_zero_respelling_is_refused() -> None:
    kwargs = _genuine_condition_kwargs()
    phase = np.array(kwargs["phase_mean_rewards"], dtype=np.float64)  # type: ignore[arg-type]
    phase[0] = -0.0
    kwargs["phase_mean_rewards"] = phase
    with pytest.raises(
        ValueError, match="phase_mean_rewards must reconstruct from online_rewards"
    ):
        ConditionResult(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field", ["mean_forgetting", "max_forgetting", "backward_transfer"]
)
def test_summary_scalar_negative_zero_respelling_is_refused(field: str) -> None:
    kwargs = _genuine_condition_kwargs()
    kwargs["summary"] = dataclasses.replace(  # type: ignore[arg-type]
        kwargs["summary"], **{field: -0.0}  # type: ignore[arg-type]
    )
    with pytest.raises(
        ValueError, match=rf"summary\.{field} must reconstruct from primitive arrays"
    ):
        ConditionResult(**kwargs)  # type: ignore[arg-type]


def test_per_task_forgetting_negative_zero_respelling_is_refused() -> None:
    kwargs = _genuine_condition_kwargs()
    summary = kwargs["summary"]
    forgetting = np.array(summary.per_task_forgetting, dtype=np.float64)  # type: ignore[attr-defined]
    forgetting[0] = -0.0
    kwargs["summary"] = dataclasses.replace(  # type: ignore[arg-type]
        summary, per_task_forgetting=forgetting  # type: ignore[arg-type]
    )
    with pytest.raises(
        ValueError,
        match="summary.per_task_forgetting must reconstruct from performance_matrix",
    ):
        ConditionResult(**kwargs)  # type: ignore[arg-type]


def test_interference_negative_zero_respelling_is_refused() -> None:
    kwargs = _genuine_condition_kwargs()
    kwargs["interference_forgetting"] = -0.0
    with pytest.raises(
        ValueError, match="interference_forgetting must reconstruct from performance_matrix"
    ):
        ConditionResult(**kwargs)  # type: ignore[arg-type]


def test_wrong_phase_value_still_refused() -> None:
    kwargs = _genuine_condition_kwargs()
    phase = np.array(kwargs["phase_mean_rewards"], dtype=np.float64)  # type: ignore[arg-type]
    phase[0] = 0.25
    kwargs["phase_mean_rewards"] = phase
    with pytest.raises(
        ValueError, match="phase_mean_rewards must reconstruct from online_rewards"
    ):
        ConditionResult(**kwargs)  # type: ignore[arg-type]


def test_genuine_aggregate_still_validates() -> None:
    AggregateEvidence(**_genuine_aggregate_kwargs())  # type: ignore[arg-type]


def test_probe_reward_negative_zero_respelling_is_refused() -> None:
    kwargs = _genuine_aggregate_kwargs()
    kwargs["recurrent_a_probe_reward"] = -0.0
    with pytest.raises(
        ValueError,
        match="recurrent_a_probe_reward must match joint_adaptive_performance_matrix",
    ):
        AggregateEvidence(**kwargs)  # type: ignore[arg-type]


def test_interval_estimate_negative_zero_respelling_is_refused() -> None:
    kwargs = _genuine_aggregate_kwargs()
    kwargs["reward_uplift_interval"] = BootstrapInterval(
        estimate=-0.0,
        lower=-0.5,
        upper=0.5,
        confidence_level=0.95,
        resamples=100,
        sample_size=1,
    )
    with pytest.raises(
        ValueError, match="reward interval estimate must match reward_uplift_over_frozen"
    ):
        AggregateEvidence(**kwargs)  # type: ignore[arg-type]


def test_probe_reward_matching_negative_zero_matrix_element_still_validates() -> None:
    # The binding is to the stored matrix element, not a blanket ban:
    # a claimed -0.0 that bit-matches the matrix element stays valid.
    kwargs = _genuine_aggregate_kwargs()
    matrix = np.array(kwargs["joint_adaptive_performance_matrix"], dtype=np.float64)  # type: ignore[arg-type]
    matrix[-1, 0] = -0.0
    kwargs["joint_adaptive_performance_matrix"] = matrix
    kwargs["recurrent_a_probe_reward"] = -0.0
    AggregateEvidence(**kwargs)  # type: ignore[arg-type]
