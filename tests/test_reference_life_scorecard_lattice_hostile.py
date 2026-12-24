"""Hostile checks: reward totals bind to the exact float32 reward lattice.

The streaming producer accumulates float32 rewards sequentially in float64.
The fixed plan's reward values are float32 multiples of 2**-30 (0.0, 1.0,
float32(0.005) = 5368709 * 2**-30) and its horizons stay below 2**15
events, so every sequential partial sum is exact in float64 and a genuine
total equals its count-product form bit for bit, in any event order.  The
validator previously accepted totals within a spacing-scaled tolerance
(up to ~3e-7 at the RiverSwim horizon) and phase sums within 1e-9 of the
total, so an off-lattice total no producer run can emit was accepted as an
"exact reward lattice" record.  These tests pin the exact binding.
"""

from __future__ import annotations

import copy
import math
import random
import struct
from typing import Any

import pytest

from alberta_framework.benchmarks import reference_life_scorecard as scorecard
from alberta_framework.benchmarks.reference_life_scorecard import (
    StreamingRunSummary,
    build_development_plan,
    parameter_change_check,
)

pytestmark = pytest.mark.unit

LOW = struct.unpack("f", struct.pack("f", 0.005))[0]
SWITCHING_VALUES = [0.0, 1.0]
RIVERSWIM_VALUES = [0.0, 0.005, 1.0]


def _seq_sum(rewards: list[float]) -> float:
    total = 0.0
    for reward in rewards:
        total += reward
    return total


def test_producer_totals_match_the_lattice_exactly() -> None:
    rng = random.Random(20261218)
    for _ in range(300):
        n = rng.choice([50, 250, 2000, 4000])
        rewards = [rng.choice([0.0, 1.0]) for _ in range(n)]
        assert scorecard._reward_lattice_matches(
            _seq_sum(rewards), event_count=n, reward_values=SWITCHING_VALUES
        )
        n = rng.choice([50, 2000, 20000])
        rewards = [rng.choice([0.0, LOW, 1.0]) for _ in range(n)]
        assert scorecard._reward_lattice_matches(
            _seq_sum(rewards), event_count=n, reward_values=RIVERSWIM_VALUES
        )
    # Adversarial orders stay exact.
    for rewards in ([1.0] * 20000, [LOW] * 20000, [LOW] * 19999 + [1.0]):
        assert scorecard._reward_lattice_matches(
            _seq_sum(rewards), event_count=20000, reward_values=RIVERSWIM_VALUES
        )


def test_streaming_summary_roundtrips_through_the_lattice() -> None:
    rng = random.Random(7)
    summary = StreamingRunSummary.for_switching(
        horizon=4000, phase_length=250, post_switch_window=50
    )
    for index in range(4000):
        summary.observe(
            reward=rng.choice([0.0, 1.0]),
            oracle_reward=1.0,
            regime_id=(index // 250) % 2,
            parameters_changed=False,
            next_state_index=rng.choice([0, 1]),
        )
    payload = summary.finalize()
    assert scorecard._reward_lattice_matches(
        payload["reward_sum"], event_count=4000, reward_values=SWITCHING_VALUES
    )
    assert (
        math.fsum(payload["phase_reward_sums"]).hex()
        == payload["reward_sum"].hex()
    )


@pytest.mark.parametrize(
    ("total", "event_count", "values"),
    [
        (2000.0 + 5e-12, 4000, SWITCHING_VALUES),
        (2000.0 - 5e-12, 4000, SWITCHING_VALUES),
        (1000.0 + 500 * LOW + 5e-9, 20000, RIVERSWIM_VALUES),
        (1000.0 + 500 * LOW - 5e-9, 20000, RIVERSWIM_VALUES),
        (-0.0, 4000, SWITCHING_VALUES),
        (-0.0, 20000, RIVERSWIM_VALUES),
        (-0.0, 4000, [0.0]),
        (5e-13, 4000, [0.0]),
    ],
)
def test_off_lattice_totals_are_refused(
    total: float, event_count: int, values: list[float]
) -> None:
    assert not scorecard._reward_lattice_matches(
        total, event_count=event_count, reward_values=values
    )


def _switching_outcome() -> dict[str, Any]:
    resource = scorecard._canonical_initial_resource_payload(
        "switching_two_state", "random"
    )
    window = {
        "event_count": 50,
        "reward_sum": 25.0,
        "mean_reward": 0.5,
        "mean_oracle_regret": 0.5,
    }
    return {
        "summary_mode": "streaming_o1_no_retained_events",
        "configured_horizon": 4000,
        "accepted_events": 4000,
        "reward_sum": 2000.0,
        "mean_reward": 0.5,
        "oracle_reward_sum": 4000.0,
        "regret_sum": 2000.0,
        "parameter_change_events": 0,
        "phase_event_counts": [2000, 2000],
        "phase_reward_sums": [1000.0, 1000.0],
        "windows": {
            name: dict(window) for name in ("initial_a", "first_b", "return_a")
        },
        "high_end_visit_count": None,
        "high_end_visit_rate": None,
        "environment_rng_cursor": 4000,
        "transcript_sha256": "1" * 64,
        "resources": {"initial": dict(resource), "final": dict(resource)},
        "parameter_change_check": parameter_change_check("random", 0),
    }


def _validate(outcome: dict[str, Any]) -> None:
    plan = build_development_plan()
    scorecard._validate_completed_outcome(
        outcome,
        environment="switching_two_state",
        arm="random",
        protocol=plan.protocol("switching_two_state"),
        expected_initial_resource=scorecard._canonical_initial_resource_payload(
            "switching_two_state", "random"
        ),
        path="outcome",
    )


def test_completed_outcome_accepts_genuine_and_refuses_phase_forgery() -> None:
    _validate(_switching_outcome())

    forged = copy.deepcopy(_switching_outcome())
    forged["phase_reward_sums"] = [1000.0 + 5e-10, 1000.0]
    with pytest.raises(ValueError, match="phase_reward_sums is inconsistent"):
        _validate(forged)

    forged = copy.deepcopy(_switching_outcome())
    forged["reward_sum"] = 2000.0 + 5e-12
    forged["mean_reward"] = forged["reward_sum"] / 4000
    forged["regret_sum"] = forged["oracle_reward_sum"] - forged["reward_sum"]
    with pytest.raises(ValueError):
        _validate(forged)
