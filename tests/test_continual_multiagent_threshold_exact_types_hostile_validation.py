"""Hostile exact-type binding for continual-multiagent threshold limits.

``_validate_threshold_policy`` read the nine float acceptance limits through
``_finite_number``, which accepts JSON ints.  The producer coerces every
limit through ``validated_float32_scalar`` in ``AcceptanceThresholds``, so a
genuine artifact always carries floats, and ``content.thresholds`` sits
inside the digest-covered ``$.content``.  An int spelling of a limit
(``5`` for ``5.0``, ``16`` for ``16.0``) therefore validated and minted a
second content digest for identical evidence.  These tests drive the policy
validator with the canonical producer payload mutated only in type (or to
integral stronger limits), so only the exact-type binding can refuse them.
"""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.continual_multiagent import AcceptanceThresholds
from alberta_framework.evaluation.continual_multiagent_artifact import (
    _threshold_payload,
    _validate_threshold_policy,
)

pytestmark = pytest.mark.unit


def _errors(payload: dict[str, object]) -> list[str]:
    errors: list[str] = []
    _validate_threshold_policy(payload, errors)
    return errors


def _mutated(**changes: object) -> dict[str, object]:
    payload = _threshold_payload(AcceptanceThresholds())
    payload.update(changes)
    return payload


def test_canonical_producer_thresholds_pass() -> None:
    assert _errors(_threshold_payload(AcceptanceThresholds())) == []


def test_stronger_float_limits_pass() -> None:
    payload = _mutated(
        minimum_recurrence_recovery_fraction=1.0,
        maximum_mean_forgetting=0.0,
        maximum_update_latency_ms=4.5,
    )
    assert _errors(payload) == []


@pytest.mark.parametrize(
    "changes",
    [
        {"maximum_mean_recurrence_recovery_steps": 16},
        {"maximum_update_latency_ms": 5},
        {"minimum_recurrence_recovery_fraction": 1},
        {"maximum_mean_forgetting": 0},
        {"maximum_mean_stability_gap": 0},
        {"maximum_interference_forgetting": 0},
        {"minimum_recurrent_a_probe_reward": 1},
    ],
)
def test_int_spelled_limits_are_refused(changes: dict[str, object]) -> None:
    errors = _errors(_mutated(**changes))
    key = next(iter(changes))
    assert any(key in error for error in errors)


def test_weaker_float_limit_is_refused() -> None:
    errors = _errors(_mutated(maximum_mean_forgetting=0.06))
    assert any("maximum_mean_forgetting" in error for error in errors)


def test_bool_spelled_limit_is_refused() -> None:
    errors = _errors(_mutated(maximum_mean_forgetting=False))
    assert any("maximum_mean_forgetting" in error for error in errors)
