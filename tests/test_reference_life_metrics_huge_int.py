"""Huge-int fail-closed gates for public reference-life metrics records.

``ReferenceLifeMetricsState.__post_init__`` checks its accumulators with
``math.isfinite``; an int accumulator beyond the float64 range used to leak
``OverflowError`` past the gate's documented ``ValueError`` refusals.
Checkpoint restore decodes accumulators from hex-float strings, so this
closes the remaining public record boundary.
"""

from __future__ import annotations

import pytest

from alberta_framework.reference_life import (
    REFERENCE_LIFE_METRICS_SCHEMA,
    ReferenceLifeMetricsState,
)

pytestmark = pytest.mark.unit

_HUGE = 10**400


def _legal_state(**overrides: object) -> ReferenceLifeMetricsState:
    payload: dict[str, object] = {
        "schema": REFERENCE_LIFE_METRICS_SCHEMA,
        "config_sha256": "0" * 64,
        "accepted_events": 0,
        "parameter_change_events": 0,
        "reward_sum": 0.0,
        "oracle_reward_sum": 0.0,
        "regret_sum": 0.0,
        "phase_event_counts": (0, 0),
        "phase_reward_sums": (0.0, 0.0),
        "phase_regret_sums": (0.0, 0.0),
        "phase_switches": 0,
        "current_phase": 0,
        "current_segment_events": 0,
        "current_segment_reward": 0.0,
        "current_segment_regret": 0.0,
        "first_completed_segment_reward": (None, None),
        "latest_completed_segment_reward": (None, None),
    }
    payload.update(overrides)
    return ReferenceLifeMetricsState(**payload)  # type: ignore[arg-type]


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_metrics_state_refuses_huge_int_accumulators(huge: int) -> None:
    with pytest.raises(ValueError, match="metric accumulators must be finite"):
        _legal_state(reward_sum=huge)
    with pytest.raises(ValueError, match="metric accumulators must be finite"):
        _legal_state(phase_reward_sums=(huge, 0.0))


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_metrics_state_refuses_huge_int_segment_metrics(huge: int) -> None:
    with pytest.raises(ValueError, match="optional segment metrics must be finite"):
        _legal_state(first_completed_segment_reward=(huge, None))


def test_metrics_state_keeps_ordinary_numbers() -> None:
    legal = _legal_state(reward_sum=3, first_completed_segment_reward=(1.5, None))
    assert legal.reward_sum == 3
    with pytest.raises(ValueError, match="metric accumulators must be finite"):
        _legal_state(reward_sum=float("inf"))
