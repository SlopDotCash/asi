"""Hostile exact-type binding for continual-multiagent seed/aggregate evidence.

``_validate_seed_and_aggregate_consistency`` bound claimed values to the
recomputed expectations with bare ``!=`` (``learning_mask``,
``recurrence_recovery_steps``, ``resource_budget`` ints) and int-or-float
helpers (``_finite_number`` / ``_numbers_match`` / ``_finite_vector``).
Python equality conflates JSON ``true`` with ``1`` and ``1.0`` with ``1``,
so a record carrying the wrong JSON types was credited as consistent with
the primitives even though seed summaries, the aggregate, intervals, and
checks sit inside the digest-covered ``$.content``.  These tests drive
the consistency validator with a primitive-consistent synthetic record
(30 identical held-out seeds) whose values are mutated only in type, so
only the exact-type binding can refuse them.  Every mutated value is
chosen integral (``1.0``, ``0.0``, ``10``) so the alias is genuinely
value-preserving and the unpatched validator credits it.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from alberta_framework.evaluation.continual_multiagent import (
    paired_bootstrap_mean_interval,
)
from alberta_framework.evaluation.continual_multiagent_artifact import (
    _interval_payload,
    _validate_scientific_check_bindings,
    _validate_seed_and_aggregate_consistency,
    wilson_score_interval,
)

pytestmark = pytest.mark.unit

_MATRIX = [[1.0, 0.0], [1.0, 1.0], [1.0, 1.0]]
_BUDGET = {"state_scalars": 10, "state_bytes": 48, "action_scalars_per_step": 2}


def _condition(mask: list[bool], prequential: float) -> dict[str, object]:
    return {
        "learning_mask": list(mask),
        "prequential_reward": prequential,
        "final_probe_reward": 1.0,
        "phase_mean_rewards": [1.0, 1.0, 1.0],
        "read_only_probe_matrix": copy.deepcopy(_MATRIX),
        "mean_forgetting": 0.0,
        "maximum_forgetting": 0.0,
        "backward_transfer": 0.0,
        "mean_stability_gap": 0.0,
        "maximum_stability_gap": 0.0,
        "per_task_final_performance": [1.0, 1.0],
        "per_task_forgetting": [0.0, 0.0],
        "per_task_backward_transfer": [0.0, 0.0],
        "recovery_lengths": [2, 1],
        "recurrence_recovery_steps": 1,
        "interference_forgetting": 0.0,
        "controller_budget": dict(_BUDGET),
    }


def _content() -> dict[str, object]:
    config = {
        "bootstrap_resamples": 64,
        "bootstrap_seed": 7,
        "confidence_level": 0.95,
    }
    seeds = [
        {
            "seed": seed,
            "conditions": {
                "frozen": _condition([False, False], 0.0),
                "learner_only": _condition([True, False], 0.0),
                "joint_adaptive": _condition([True, True], 1.0),
            },
        }
        for seed in range(30, 60)
    ]
    diffs = np.ones(30, dtype=np.float64)
    reward_interval = _interval_payload(
        paired_bootstrap_mean_interval(
            diffs, confidence_level=0.95, resamples=64, seed=7
        )
    )
    coadaptation_interval = _interval_payload(
        paired_bootstrap_mean_interval(
            diffs, confidence_level=0.95, resamples=64, seed=8
        )
    )
    aggregate = {
        "seed_count": 30,
        "seeds": list(range(30, 60)),
        "mean_prequential_reward": {
            "frozen": 0.0,
            "learner_only": 0.0,
            "joint_adaptive": 1.0,
        },
        "reward_uplift_over_frozen": 1.0,
        "reward_uplift_over_frozen_paired_interval": reward_interval,
        "coadaptation_uplift_over_learner_only": 1.0,
        "coadaptation_uplift_over_learner_only_paired_interval": (
            coadaptation_interval
        ),
        "joint_adaptive_phase_rewards": [1.0, 1.0, 1.0],
        "joint_adaptive_read_only_probe_matrix": copy.deepcopy(_MATRIX),
        "recurrent_a_probe_reward": 1.0,
        "mean_forgetting": 0.0,
        "maximum_forgetting": 0.0,
        "mean_interference_forgetting": 0.0,
        "recurrence_recovery_fraction": 1.0,
        "recurrence_recovery_fraction_interval": wilson_score_interval(
            30, 30, confidence_level=0.95
        ),
        "mean_recurrence_recovery_steps_among_recovered_seeds": 1.0,
        "mean_stability_gap": 0.0,
        "resource_budget": {**_BUDGET, "identical_across_conditions": True},
        "all_scientific_and_timing_values_finite": True,
    }
    return {
        "configuration": config,
        "seed_summaries": seeds,
        "aggregate": aggregate,
    }


def _errors(content: dict[str, object]) -> list[str]:
    errors: list[str] = []
    _validate_seed_and_aggregate_consistency(content, errors)
    return errors


def _assert_refused(content: dict[str, object], fragment: str) -> None:
    errors = _errors(content)
    assert any(fragment in error for error in errors), errors


def test_exact_producer_record_is_credited() -> None:
    assert _errors(_content()) == []


def test_int_learning_mask_is_refused() -> None:
    content = _content()
    content["seed_summaries"][0]["conditions"]["frozen"]["learning_mask"] = [0, 0]
    _assert_refused(content, "learning_mask is inconsistent with the protocol")


def test_float_learning_mask_is_refused() -> None:
    content = _content()
    content["seed_summaries"][0]["conditions"]["joint_adaptive"][
        "learning_mask"
    ] = [1.0, 1.0]
    _assert_refused(content, "learning_mask is inconsistent with the protocol")


def test_float_recovery_steps_are_refused() -> None:
    content = _content()
    content["seed_summaries"][0]["conditions"]["learner_only"][
        "recurrence_recovery_steps"
    ] = 1.0
    _assert_refused(
        content, "recurrence_recovery_steps is inconsistent with recovery_lengths"
    )


def test_bool_recovery_steps_are_refused() -> None:
    content = _content()
    content["seed_summaries"][0]["conditions"]["frozen"][
        "recurrence_recovery_steps"
    ] = True
    _assert_refused(
        content, "recurrence_recovery_steps is inconsistent with recovery_lengths"
    )


def test_int_prequential_reward_is_refused() -> None:
    content = _content()
    content["seed_summaries"][0]["conditions"]["frozen"]["prequential_reward"] = 0
    _assert_refused(content, "prequential_reward must be finite")


def test_int_final_probe_reward_is_refused() -> None:
    content = _content()
    content["seed_summaries"][0]["conditions"]["joint_adaptive"][
        "final_probe_reward"
    ] = 1
    _assert_refused(
        content, "final_probe_reward is inconsistent with read_only_probe_matrix"
    )


def test_int_phase_mean_element_is_refused() -> None:
    content = _content()
    content["seed_summaries"][0]["conditions"]["joint_adaptive"][
        "phase_mean_rewards"
    ] = [1, 1.0, 1.0]
    _assert_refused(content, "phase_mean_rewards must contain only finite numbers")


def test_int_probe_matrix_element_is_refused() -> None:
    content = _content()
    content["seed_summaries"][0]["conditions"]["joint_adaptive"][
        "read_only_probe_matrix"
    ][0][0] = 1
    _assert_refused(content, "read_only_probe_matrix")


def test_int_aggregate_mean_is_refused() -> None:
    content = _content()
    content["aggregate"]["mean_prequential_reward"]["joint_adaptive"] = 1
    _assert_refused(
        content,
        "mean_prequential_reward.joint_adaptive is inconsistent with seed summaries",
    )


def test_int_interval_estimate_is_refused() -> None:
    content = _content()
    content["aggregate"]["reward_uplift_over_frozen_paired_interval"][
        "estimate"
    ] = 1
    _assert_refused(
        content, "estimate is inconsistent with paired seed summaries"
    )


def test_int_recovery_fraction_is_refused() -> None:
    content = _content()
    content["aggregate"]["recurrence_recovery_fraction"] = 1
    _assert_refused(
        content, "recurrence_recovery_fraction is inconsistent with seed summaries"
    )


def test_float_resource_budget_is_refused() -> None:
    content = _content()
    content["aggregate"]["resource_budget"]["state_scalars"] = 10.0
    _assert_refused(
        content,
        "resource_budget.state_scalars is inconsistent with seed summaries",
    )


def test_wrong_value_is_still_refused() -> None:
    content = _content()
    content["seed_summaries"][0]["conditions"]["joint_adaptive"][
        "final_probe_reward"
    ] = 0.5
    _assert_refused(
        content, "final_probe_reward is inconsistent with read_only_probe_matrix"
    )


def _check_errors(checks: dict[str, dict[str, object]]) -> list[str]:
    errors: list[str] = []
    _validate_scientific_check_bindings(
        checks,
        thresholds={
            "minimum_seed_count": 30,
            "maximum_mean_forgetting": 0.5,
        },
        aggregate={
            "seed_count": 30,
            "seeds": list(range(30, 60)),
            "mean_forgetting": 0.0,
            "all_scientific_and_timing_values_finite": True,
            "resource_budget": {"identical_across_conditions": True},
        },
        errors=errors,
    )
    return errors


def test_exact_check_record_is_credited() -> None:
    checks = {
        "seed_count": {"actual": 30.0, "comparator": ">=", "threshold": 30.0},
        "mean_forgetting": {"actual": 0.0, "comparator": "<=", "threshold": 0.5},
    }
    assert _check_errors(checks) == []


def test_int_check_actual_is_refused() -> None:
    checks = {
        "seed_count": {"actual": 30, "comparator": ">=", "threshold": 30.0},
    }
    errors = _check_errors(checks)
    assert any("actual is inconsistent" in error for error in errors), errors


def test_int_check_threshold_is_refused() -> None:
    checks = {
        "seed_count": {"actual": 30.0, "comparator": ">=", "threshold": 30},
    }
    errors = _check_errors(checks)
    assert any("threshold is inconsistent" in error for error in errors), errors
