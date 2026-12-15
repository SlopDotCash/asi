"""Hostile exact-type binding for claimed IA condition summaries.

``_compare_claimed_summary`` compared claimed integer counters and vector
elements with bare ``!=``.  Python equality conflates JSON ``true`` with
``1``, ``1.0`` with ``1``, and ``-0.0`` with ``0.0``, so a summary carrying
the wrong JSON types was credited as consistent with the primitives even
though the summary sits inside the digest-covered ``$.content``.  These
tests drive ``_parse_condition`` with primitive-consistent payloads whose
summaries are mutated only in value type, so only the exact-type binding
can refuse them.
"""

from __future__ import annotations

import copy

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


def _summary_errors(payload: dict[str, object]) -> list[str]:
    errors: list[str] = []
    result = _parse_condition(
        payload,
        seed=30,
        condition="partner_alone",
        config=_CONFIG,
        location=_LOCATION,
        errors=errors,
    )
    assert result is not None
    return [error for error in errors if ".summary." in error]


def _mutated(rewards: list[float], field: str, value: object) -> dict[str, object]:
    payload = _condition_payload(rewards)
    summary = payload["summary"]
    assert isinstance(summary, dict)
    summary[field] = value
    return payload


_ONES = [1.0] * 8
_ZEROS = [0.0] * 8


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("executed_accepted_recommendations", False),
        ("action_changing_interventions", 0.0),
        ("executed_action_credit_mismatches", False),
        ("mean_reward", 1),
        ("changed_action_intervention_rate", 0),
    ],
)
def test_scalar_type_aliases_are_refused(field: str, value: object) -> None:
    errors = _summary_errors(_mutated(_ONES, field, value))
    assert any(field in error for error in errors)


def test_recovery_length_type_aliases_are_refused() -> None:
    payload = _condition_payload(_ONES)
    summary = payload["summary"]
    assert isinstance(summary, dict)
    exact = summary["recovery_lengths"]
    assert isinstance(exact, list)

    float_alias = copy.deepcopy(payload)
    float_summary = float_alias["summary"]
    assert isinstance(float_summary, dict)
    float_summary["recovery_lengths"] = [float(value) for value in exact]
    assert any(
        "recovery_lengths" in error for error in _summary_errors(float_alias)
    )

    bool_alias = copy.deepcopy(payload)
    bool_summary = bool_alias["summary"]
    assert isinstance(bool_summary, dict)
    bool_summary["recovery_lengths"] = [
        bool(value) if value in (0, 1) else value for value in exact
    ]
    assert any(
        "recovery_lengths" in error for error in _summary_errors(bool_alias)
    )


@pytest.mark.parametrize(
    "phase_means",
    [
        [1, 1.0],
        [True, 1.0],
        [1.0, 1],
    ],
)
def test_phase_mean_type_aliases_are_refused(phase_means: list[object]) -> None:
    errors = _summary_errors(_mutated(_ONES, "phase_mean_rewards", phase_means))
    assert any("phase_mean_rewards" in error for error in errors)


def test_negative_zero_phase_mean_is_refused() -> None:
    errors = _summary_errors(
        _mutated(_ZEROS, "phase_mean_rewards", [-0.0, 0.0])
    )
    assert any("phase_mean_rewards" in error for error in errors)


@pytest.mark.parametrize("rewards", [_ONES, _ZEROS])
def test_exact_producer_summaries_are_credited(rewards: list[float]) -> None:
    assert _summary_errors(_condition_payload(rewards)) == []


def test_wrong_summary_values_stay_refused() -> None:
    errors = _summary_errors(
        _mutated(_ONES, "executed_accepted_recommendations", 2)
    )
    assert any(
        "executed_accepted_recommendations" in error for error in errors
    )
    errors = _summary_errors(_mutated(_ONES, "phase_mean_rewards", [0.5, 1.0]))
    assert any("phase_mean_rewards" in error for error in errors)
