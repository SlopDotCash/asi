"""Exact-type contracts for the reference-life metrics lane.

The rest of ``reference_life`` validates hostile identities through
``_require_regime_id`` / ``_require_finite_real`` / ``_require_exact_bool``;
the metrics config/state/adapter must not accept equality aliases (bool,
float, or string spellings of numbers) or leak ``TypeError`` /
``OverflowError`` where sibling validators raise ``ValueError``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from alberta_framework.reference_life import (
    REFERENCE_LIFE_METRICS_SCHEMA,
    REFERENCE_METRICS_CONFIG_SCHEMA,
    PendingOutcome,
    ReferenceLifeMetricsAdapter,
    ReferenceLifeMetricsConfig,
)


class _StrSubclass(str):
    pass


def _adapter_and_state() -> tuple[ReferenceLifeMetricsAdapter, Any]:
    adapter = ReferenceLifeMetricsAdapter()
    return adapter, adapter.init(initial_phase=0)


@pytest.mark.parametrize("phase", [True, 1.0, "1"])
def test_metrics_init_rejects_phase_aliases(phase: Any) -> None:
    adapter = ReferenceLifeMetricsAdapter()
    with pytest.raises(ValueError, match="initial_phase"):
        adapter.init(initial_phase=phase)


@pytest.mark.parametrize(
    "overrides",
    [
        {"phase": True},
        {"phase": 1.0},
        {"reward": "1.5"},
        {"reward": True},
        {"reward": 10**400},
        {"oracle_reward": "2.0"},
        {"oracle_reward": False},
        {"parameters_changed": "1"},
        {"parameters_changed": 0.5},
        {"parameters_changed": 2},
    ],
)
def test_metrics_observe_rejects_aliases(overrides: dict[str, Any]) -> None:
    adapter, state = _adapter_and_state()
    # Two accepted events first so an out-of-range parameters_changed count
    # cannot be masked by the parameter-changes<=accepted-events invariant.
    for _ in range(2):
        state = adapter.observe(
            state, phase=0, reward=1.0, oracle_reward=2.0, parameters_changed=False
        )
    kwargs: dict[str, Any] = {
        "phase": 0,
        "reward": 1.0,
        "oracle_reward": 2.0,
        "parameters_changed": False,
    }
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        adapter.observe(state, **kwargs)


def test_metrics_observe_still_accepts_exact_inputs() -> None:
    adapter, state = _adapter_and_state()
    observed = adapter.observe(state, phase=1, reward=1, oracle_reward=2.0, parameters_changed=True)
    assert observed.accepted_events == 1
    assert observed.reward_sum == 1.0
    assert type(observed.current_phase) is int
    assert observed.parameter_change_events == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema": _StrSubclass(REFERENCE_METRICS_CONFIG_SCHEMA)},
        {"mode": _StrSubclass("stationary")},
        {"oracle_regret": 1},
    ],
)
def test_metrics_config_rejects_aliases(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ReferenceLifeMetricsConfig(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema": _StrSubclass(REFERENCE_LIFE_METRICS_SCHEMA)},
        {"current_phase": True},
        {"current_phase": 1.0},
        {"reward_sum": True},
        {"reward_sum": "1.0"},
        {"reward_sum": 10**400},
        {"phase_event_counts": (0.0, 0.0)},
        {"phase_event_counts": [0, 0]},
        {"phase_reward_sums": (True, 0.0)},
        {"first_completed_segment_reward": ("1.0", None)},
    ],
)
def test_metrics_state_rejects_aliases(overrides: dict[str, Any]) -> None:
    _, state = _adapter_and_state()
    with pytest.raises(ValueError):
        dataclasses.replace(state, **overrides)


def test_pending_outcome_huge_oracle_reward_is_value_error() -> None:
    with pytest.raises(ValueError, match="oracle reward"):
        PendingOutcome(
            transaction=object(),  # type: ignore[arg-type]
            regime_id=0,
            oracle_reward=10**400,  # type: ignore[arg-type]
        )
