"""Hostile negative-zero respellings at continual_ia reconstruction bindings.

The reconstruction bindings in ``IAConditionResult.__post_init__`` and
``aggregate_ia_evidence`` compared summaries sign-blindly (plain ``!=`` for
``mean_reward`` / ``changed_action_intervention_rate`` and
``np.array_equal`` for ``phase_mean_rewards`` and the observe-only reward
identity). A respelled ``-0.0`` therefore validated, was stored, and
serialized to different artifact payload bytes (``-0.0`` vs ``0.0``) for
identical evidence, producing a second scientific-content digest.

Genuine producer values recompute bit-for-bit from the same primitives
(``float(np.mean(rewards))``, ``changed / steps``,
``_phase_means(rewards, config)``), and the benchmark environment
(``SwitchingTwoStateMDP`` with the default payoff matrices used by
``_make_env``) emits only ``+0.0`` / ``1.0`` rewards, so sign-exact
bindings refuse only respellings.
"""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.evaluation.continual_ia import (
    CONDITION_NAMES,
    RECOMMENDATION_CONDITIONS,
    ConditionTiming,
    ContinualIAConfig,
    IAConditionResult,
    _condition_budgets,
    _make_ia,
    _make_partner,
    _phase_means,
    _recovery_lengths,
    aggregate_ia_evidence,
)

pytestmark = pytest.mark.unit

_CONFIG = ContinualIAConfig(
    num_steps=8, phase_length=4, recovery_window=2, bootstrap_resamples=1_000
)
_BUDGETS = _condition_budgets(_CONFIG, _make_partner(_CONFIG), _make_ia(_CONFIG))
# Phase 0 all zero (+0.0), phase 1 all one: phase means are exactly [0.0, 1.0].
_REWARDS = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
_ZEROS = np.zeros(8, dtype=np.float64)


def _result(
    condition: str,
    rewards: np.ndarray,
    *,
    mean: float | None = None,
    phases: np.ndarray | None = None,
    rate: float = 0.0,
) -> IAConditionResult:
    steps = int(rewards.shape[0])
    zeros_i = np.zeros(steps, dtype=np.int64)
    neg_i = np.full(steps, -1, dtype=np.int64)
    rec = condition in RECOMMENDATION_CONDITIONS
    accept_all = condition == "accept_always"
    accepted = np.zeros(steps, dtype=np.bool_)
    if accept_all:
        accepted[1:] = True  # first transition has no prior acceptance
    return IAConditionResult(
        seed=30,
        condition=condition,  # type: ignore[arg-type]
        rewards=rewards,
        executed_actions=zeros_i,
        credited_actions=zeros_i,
        recommendations=zeros_i if rec else neg_i,
        partner_proposals=zeros_i if rec else neg_i,
        accepted_recommendations=accepted,
        mean_reward=float(np.mean(rewards)) if mean is None else mean,
        phase_mean_rewards=(
            _phase_means(rewards, _CONFIG) if phases is None else phases
        ),
        recovery_lengths=_recovery_lengths(rewards, _CONFIG),
        nominal_recommendation_decisions=steps if rec else 0,
        nominal_accepted_recommendations=steps if accept_all else 0,
        executed_accepted_recommendations=steps - 1 if accept_all else 0,
        action_changing_interventions=0,
        changed_action_intervention_rate=rate,
        executed_action_credit_mismatches=0,
        controller_budget=_BUDGETS[condition],  # type: ignore[index]
        timing=ConditionTiming(wall_seconds=1.0, mean_step_latency_ms=1.0),
    )


def _group(
    *,
    observe_rewards: np.ndarray | None = None,
    phase_mutation: object = None,
) -> list[IAConditionResult]:
    results = []
    for condition in CONDITION_NAMES:
        rewards = (
            observe_rewards
            if condition == "observe_only" and observe_rewards is not None
            else _REWARDS
        )
        phases = None
        if phase_mutation is not None and condition == "partner_alone":
            phases = _phase_means(rewards, _CONFIG).copy()
            phases[0] = phase_mutation  # type: ignore[assignment]
        results.append(_result(condition, rewards, phases=phases))
    return results


def test_genuine_result_validates() -> None:
    result = _result("partner_alone", _REWARDS)
    assert result.mean_reward == 0.5
    assert not bool(np.signbit(result.phase_mean_rewards[0]))


def test_negative_zero_mean_reward_is_refused() -> None:
    with pytest.raises(
        ValueError, match="mean_reward does not match the primitive rewards"
    ):
        _result("partner_alone", _ZEROS, mean=-0.0)


def test_negative_zero_intervention_rate_is_refused() -> None:
    with pytest.raises(
        ValueError,
        match="changed action intervention rate does not match primitive actions",
    ):
        _result("partner_alone", _REWARDS, rate=-0.0)


def test_wrong_mean_and_rate_still_refused() -> None:
    with pytest.raises(ValueError, match="mean_reward does not match"):
        _result("partner_alone", _REWARDS, mean=0.25)
    with pytest.raises(ValueError, match="intervention rate does not match"):
        _result("partner_alone", _REWARDS, rate=0.5)


def test_genuine_aggregate_has_exact_observe_identity() -> None:
    aggregate = aggregate_ia_evidence(_group(), config=_CONFIG)
    assert aggregate.observe_only_exact_reward_identity is True


def test_negative_zero_phase_mean_is_refused() -> None:
    with pytest.raises(
        ValueError, match="phase_mean_rewards do not match rewards and config"
    ):
        aggregate_ia_evidence(_group(phase_mutation=-0.0), config=_CONFIG)


def test_wrong_phase_mean_still_refused() -> None:
    with pytest.raises(ValueError, match="phase_mean_rewards do not match"):
        aggregate_ia_evidence(_group(phase_mutation=0.5), config=_CONFIG)


def test_respelled_observe_reward_breaks_exact_identity() -> None:
    respelled = _REWARDS.copy()
    respelled[0] = -0.0
    aggregate = aggregate_ia_evidence(
        _group(observe_rewards=respelled), config=_CONFIG
    )
    assert aggregate.observe_only_exact_reward_identity is False
