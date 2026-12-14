"""Hostile-input gates for the scorecard streaming run summary."""

import math

import pytest

from alberta_framework.benchmarks.reference_life_scorecard import StreamingRunSummary


def _riverswim(horizon: int = 2) -> StreamingRunSummary:
    return StreamingRunSummary.for_riverswim(
        horizon=horizon, early_window=horizon, late_window=1, n_states=2
    )


def _observe(
    summary: StreamingRunSummary, reward: object, oracle_reward: object = 0.0
) -> None:
    summary.observe(
        reward=reward,  # type: ignore[arg-type]
        oracle_reward=oracle_reward,  # type: ignore[arg-type]
        regime_id=0,
        parameters_changed=False,
        next_state_index=0,
    )


@pytest.mark.parametrize("value", [10**400, -(10**400)])
def test_observe_rejects_huge_int_rewards_as_value_error(value: int) -> None:
    with pytest.raises(ValueError, match="finite"):
        _observe(_riverswim(), value)
    with pytest.raises(ValueError, match="finite"):
        _observe(_riverswim(), 0.0, value)


def test_observe_rejects_aggregate_overflow_without_mutating() -> None:
    summary = _riverswim()
    _observe(summary, 1e308, 1e308)
    before = summary.partial()
    with pytest.raises(ValueError, match="finite"):
        _observe(summary, 1e308, 0.0)
    # The rejected event must not be partially recorded anywhere.
    assert summary.partial() == before
    assert summary.accepted_events == 1


def test_observe_rejects_oracle_aggregate_overflow_without_mutating() -> None:
    summary = _riverswim()
    _observe(summary, 0.0, 1e308)
    before = summary.partial()
    with pytest.raises(ValueError, match="finite"):
        _observe(summary, 0.0, 1e308)
    assert summary.partial() == before


def test_observe_rejects_window_regret_overflow_without_mutating() -> None:
    summary = _riverswim(horizon=1)
    with pytest.raises(ValueError, match="finite"):
        _observe(summary, -1e308, 1e308)
    assert summary.accepted_events == 0
    assert summary.partial()["windows"]["early"] is None


def test_observe_valid_events_unchanged() -> None:
    summary = _riverswim()
    _observe(summary, 1, 2)
    _observe(summary, 3.0, 4.0)
    result = summary.finalize()
    assert result["reward_sum"] == 4.0
    assert result["oracle_reward_sum"] == 6.0
    assert result["mean_reward"] == 2.0
    assert math.isfinite(result["regret_sum"])
