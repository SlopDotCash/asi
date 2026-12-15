"""Hostile primitive-reward binding for the continual IA artifact validator.

The producer steps ``SwitchingTwoStateMDP`` with the executed action, so
every primitive reward is exactly ``+0.0`` or ``1.0`` and, from step 1 on,
is fixed by the executed actions and the payoff phase.  These tests drive
``_parse_condition`` directly with summary-consistent primitives, so only
the reward binding can refuse the fabricated traces.
"""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.evaluation.continual_ia import (
    ContinualIAConfig,
    _phase_means,
    _recovery_lengths,
    condition_controller_budgets,
)
from alberta_framework.evaluation.continual_ia_artifact import (
    _budget_payload,
    _parse_condition,
)

pytestmark = pytest.mark.unit

_CONFIG = ContinualIAConfig(num_steps=8, phase_length=4, recovery_window=2)
_ACTIONS = [0, 1, 1, 0, 0, 1, 1, 0]
# Producer-consistent rewards: phase A pays toggling, phase B pays staying;
# reward 0 is free because the initial latent state is not recorded.
_CONSISTENT = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
_LOCATION = "test.conditions.partner_alone"


def _condition_payload(rewards: list[float]) -> dict[str, object]:
    reward_array = np.asarray(rewards, dtype=np.float64)
    return {
        "primitive_records": {
            "rewards": rewards,
            "executed_actions": _ACTIONS,
            "credited_actions": _ACTIONS,
            "recommendations": [-1] * 8,
            "partner_proposals": [-1] * 8,
            "accepted_recommendations": [False] * 8,
        },
        "summary": {
            "mean_reward": float(np.mean(reward_array)),
            "phase_mean_rewards": [
                float(value) for value in _phase_means(reward_array, _CONFIG)
            ],
            "recovery_lengths": [
                int(value) for value in _recovery_lengths(reward_array, _CONFIG)
            ],
            "nominal_recommendation_decisions": 0,
            "nominal_accepted_recommendations": 0,
            "executed_accepted_recommendations": 0,
            "action_changing_interventions": 0,
            "changed_action_intervention_rate": 0.0,
            "executed_action_credit_mismatches": 0,
            "controller_budget": _budget_payload(
                condition_controller_budgets(_CONFIG)["partner_alone"]
            ),
        },
    }


def _parse(rewards: list[float]) -> list[str]:
    errors: list[str] = []
    result = _parse_condition(
        _condition_payload(rewards),
        seed=30,
        condition="partner_alone",
        config=_CONFIG,
        location=_LOCATION,
        errors=errors,
    )
    assert result is not None
    return errors


def test_producer_consistent_rewards_are_credited() -> None:
    assert _parse(_CONSISTENT) == []
    assert _parse([0.0, *_CONSISTENT[1:]]) == []


def test_fabricated_all_ones_rewards_are_refused() -> None:
    errors = _parse([1.0] * 8)
    assert any("two-state payoff schedule" in error for error in errors)
    assert not any("inconsistent with primitives" in error for error in errors)


def test_single_flipped_reward_is_refused() -> None:
    errors = _parse([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    assert any("two-state payoff schedule" in error for error in errors)


@pytest.mark.parametrize(
    "rewards",
    [
        [0.5] * 8,
        [1.0, 1.0, 2.0, 1.0, 1.0, 0.0, 1.0, 0.0],
        [1.0, 1.0, -1.0, 1.0, 1.0, 0.0, 1.0, 0.0],
        [1.0, 1.0, -0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
    ],
)
def test_out_of_domain_rewards_are_refused(rewards: list[float]) -> None:
    errors = _parse(rewards)
    assert any("two-state payoff values" in error for error in errors)
