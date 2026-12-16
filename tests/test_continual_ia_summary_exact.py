"""Claimed IA summary leaves must match the recompute exactly.

The producer emits derived summary leaves as exact floats/ints and the
validator recomputes them from the same float64 primitives, so a claimed
leaf that merely respells the recomputed value (int for float, bool/float
for int, -0.0 for +0.0, or a value inside a tolerance band) is not derived
from the primitives and must be refused.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from alberta_framework.evaluation.continual_ia_artifact import (
    _compare_claimed_summary,
    _exact_same,
    _numbers_match,
)

pytestmark = pytest.mark.unit


def _result() -> SimpleNamespace:
    return SimpleNamespace(
        mean_reward=1.0,
        changed_action_intervention_rate=0.5,
        executed_accepted_recommendations=1,
        action_changing_interventions=3,
        executed_action_credit_mismatches=0,
        phase_mean_rewards=(1.0, 0.0),
        recovery_lengths=(1, 4),
    )


def _summary() -> dict[str, object]:
    return {
        "mean_reward": 1.0,
        "changed_action_intervention_rate": 0.5,
        "executed_accepted_recommendations": 1,
        "action_changing_interventions": 3,
        "executed_action_credit_mismatches": 0,
        "phase_mean_rewards": [1.0, 0.0],
        "recovery_lengths": [1, 4],
    }


def _errors(summary: dict[str, object]) -> list[str]:
    errors: list[str] = []
    _compare_claimed_summary(summary, _result(), location="summary", errors=errors)  # type: ignore[arg-type]
    return errors


def test_genuine_summary_matches_exactly() -> None:
    assert _errors(_summary()) == []


def test_genuine_negative_zero_mean_matches() -> None:
    result = _result()
    result.mean_reward = -0.0
    summary = _summary()
    summary["mean_reward"] = -0.0
    errors: list[str] = []
    _compare_claimed_summary(summary, result, location="summary", errors=errors)  # type: ignore[arg-type]
    assert errors == []


def test_respelled_summary_leaves_are_refused() -> None:
    forged = []
    summary = _summary(); summary["mean_reward"] = 1; forged.append(summary)
    summary = _summary(); summary["mean_reward"] = 1.0 + 5e-13; forged.append(summary)
    summary = _summary(); summary["executed_accepted_recommendations"] = True; forged.append(summary)
    summary = _summary(); summary["action_changing_interventions"] = 3.0; forged.append(summary)
    summary = _summary(); summary["executed_action_credit_mismatches"] = False; forged.append(summary)
    summary = _summary(); summary["phase_mean_rewards"] = [1, 0.0]; forged.append(summary)
    summary = _summary(); summary["phase_mean_rewards"] = [1.0, -0.0]; forged.append(summary)
    summary = _summary(); summary["recovery_lengths"] = [True, 4]; forged.append(summary)
    summary = _summary(); summary["recovery_lengths"] = [1.0, 4]; forged.append(summary)
    for summary in forged:
        assert _errors(summary), summary


def test_numbers_match_is_exact() -> None:
    assert _numbers_match(1.0, 1.0)
    assert _numbers_match(-0.0, -0.0)
    assert not _numbers_match(1, 1.0)
    assert not _numbers_match(1.0 + 5e-13, 1.0)
    assert not _numbers_match(-0.0, 0.0)
    assert not _numbers_match(True, 1.0)


def test_exact_same_refuses_respelled_payload_leaves() -> None:
    expected = {
        "seeds": [30, 31],
        "seed_count": 2,
        "primary_uplift": 0.25,
        "all_values_finite": True,
        "condition_phase_mean_rewards": {"partner_alone": [0.0, 1.0]},
    }
    assert _exact_same(copy.deepcopy(expected), expected)
    forged = copy.deepcopy(expected); forged["seeds"] = [30, 31.0]
    assert not _exact_same(forged, expected)
    forged = copy.deepcopy(expected); forged["seed_count"] = 2.0
    assert not _exact_same(forged, expected)
    forged = copy.deepcopy(expected); forged["all_values_finite"] = 1
    assert not _exact_same(forged, expected)
    forged = copy.deepcopy(expected)
    forged["condition_phase_mean_rewards"] = {"partner_alone": [-0.0, 1.0]}
    assert not _exact_same(forged, expected)
