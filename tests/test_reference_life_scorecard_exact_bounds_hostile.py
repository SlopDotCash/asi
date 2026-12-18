"""Hostile checks: reward bounds bind exactly, not within scaled 1e-9 slack.

The streaming producer accumulates float32 rewards sequentially in float64.
The fixed plan's reward values are float32 multiples of 2**-30 (0.0, 1.0,
float32(0.005) = 5368709 * 2**-30) and its horizons stay below 2**15
events, so every sequential partial sum, count product, and bound product
is exact in float64.  The validator nevertheless applied scaled 1e-9
tolerances to the window/phase reward ranges and to the RiverSwim
high-end-visit bound, plus +1e-9 slack to the window-subset-of-phase
checks.  The RiverSwim tolerance (~2e-7 at the 20,000-event horizon)
admitted a lattice-exact total exceeding the visit bound by
24 * 2**-30 ~= 2.2e-8: one more right-end reward than the high-end
decisions allow, paid for with 200 fewer left-end rewards.  The range
tolerances were looser than the reward-lattice tolerance at every plan
scale, and the subset slack stacked with the lattice tolerances to admit
windows exceeding their phase.  These tests pin the exact bindings.
"""

from __future__ import annotations

import copy
import random
import struct
from typing import Any

import pytest

from alberta_framework.benchmarks import reference_life_scorecard as scorecard
from alberta_framework.benchmarks.reference_life_scorecard import (
    build_development_plan,
    parameter_change_check,
)

pytestmark = pytest.mark.unit

LOW = struct.unpack("f", struct.pack("f", 0.005))[0]
RIVER_PROTOCOL = {
    "initial_state": 0,
    "n_states": 6,
    "reward_left": 0.005,
    "reward_right": 1.0,
}


def _seq_sum(rewards: list[float]) -> float:
    total = 0.0
    for reward in rewards:
        total += reward
    return total


def _window(reward_sum: float, event_count: int, oracle_reward: float) -> dict[str, Any]:
    mean_reward = reward_sum / event_count
    return {
        "event_count": event_count,
        "reward_sum": reward_sum,
        "mean_reward": mean_reward,
        "mean_oracle_regret": oracle_reward - mean_reward,
    }


def test_genuine_windows_satisfy_the_exact_range() -> None:
    rng = random.Random(20261218)
    for _ in range(200):
        reward_sum = _seq_sum([rng.choice([0.0, 1.0]) for _ in range(50)])
        scorecard._validate_metric_window(
            _window(reward_sum, 50, 1.0),
            event_count=50,
            oracle_reward=1.0,
            minimum_reward=0.0,
            maximum_reward=1.0,
            reward_values=[0.0, 1.0],
            path="window",
        )
        reward_sum = _seq_sum([rng.choice([0.0, LOW, 1.0]) for _ in range(2000)])
        scorecard._validate_metric_window(
            _window(reward_sum, 2000, 0.9),
            event_count=2000,
            oracle_reward=0.9,
            minimum_reward=0.0,
            maximum_reward=1.0,
            reward_values=[0.0, 0.005, 1.0],
            path="window",
        )
    # Boundary windows: every event at the maximum / minimum reward.
    for reward_sum in (50.0, 0.0):
        scorecard._validate_metric_window(
            _window(reward_sum, 50, 1.0),
            event_count=50,
            oracle_reward=1.0,
            minimum_reward=0.0,
            maximum_reward=1.0,
            reward_values=[0.0, 1.0],
            path="window",
        )


def test_negative_window_total_is_refused_at_the_range() -> None:
    # -5e-13 sat inside both the old scaled range tolerance and the
    # lattice tolerance floor (1e-12); no producer accumulation is negative.
    with pytest.raises(ValueError, match="outside the exact environment range"):
        scorecard._validate_metric_window(
            _window(-5e-13, 50, 1.0),
            event_count=50,
            oracle_reward=1.0,
            minimum_reward=0.0,
            maximum_reward=1.0,
            reward_values=[0.0, 1.0],
            path="window",
        )


def test_genuine_riverswim_totals_satisfy_the_exact_visit_bound() -> None:
    rng = random.Random(7)
    for _ in range(200):
        visits = rng.choice([0, 3, 100, 2000])
        highs = rng.randint(0, visits)
        rewards = [1.0] * highs + [
            rng.choice([0.0, LOW]) for _ in range(20000 - highs)
        ]
        rng.shuffle(rewards)
        scorecard._validate_riverswim_reward_visit_consistency(
            reward_sum=_seq_sum(rewards),
            event_count=20000,
            high_end_visit_count=visits,
            protocol=RIVER_PROTOCOL,
            path="outcome",
        )
    # Equality boundary: every high-end decision pays the right-end reward
    # and every other event pays the left-end reward.
    scorecard._validate_riverswim_reward_visit_consistency(
        reward_sum=_seq_sum([1.0] * 100 + [LOW] * 19900),
        event_count=20000,
        high_end_visit_count=100,
        protocol=RIVER_PROTOCOL,
        path="outcome",
    )


@pytest.mark.parametrize(
    ("reward_sum", "event_count", "visits"),
    [
        # 101 right-end rewards against 100 high-end decisions, offset by
        # 200 fewer left-end rewards: exceeds the bound by 24 * 2**-30,
        # inside the old scaled tolerance (~2e-7), exactly on the lattice.
        (101 * 1.0 + (20000 - 100 - 200) * LOW, 20000, 100),
        # Same forgery at partial-outcome scale.
        (11 * 1.0 + (1000 - 10 - 200) * LOW, 1000, 10),
    ],
)
def test_visit_bound_forgeries_are_refused(
    reward_sum: float, event_count: int, visits: int
) -> None:
    assert scorecard._reward_lattice_matches(
        reward_sum,
        event_count=event_count,
        reward_values=[0.0, 0.005, 1.0],
    )
    with pytest.raises(ValueError, match="right-end rewards exceed"):
        scorecard._validate_riverswim_reward_visit_consistency(
            reward_sum=reward_sum,
            event_count=event_count,
            high_end_visit_count=visits,
            protocol=RIVER_PROTOCOL,
            path="outcome",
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
        "reward_sum": 1050.0,
        "mean_reward": 1050.0 / 4000,
        "oracle_reward_sum": 4000.0,
        "regret_sum": 4000.0 - 1050.0,
        "parameter_change_events": 0,
        "phase_event_counts": [2000, 2000],
        "phase_reward_sums": [50.0, 1000.0],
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


def _validate_switching(outcome: dict[str, Any]) -> None:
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


def test_completed_outcome_accepts_genuine_and_refuses_subset_forgery() -> None:
    _validate_switching(_switching_outcome())

    # Windows claim 50 + 2e-12 of phase-0 reward against a phase total of
    # 50 - 5e-11: each side sat inside its own lattice tolerance and the
    # excess inside the old +1e-9 subset slack, so the forged record was
    # accepted even though windows are subsets of their phase.
    forged = copy.deepcopy(_switching_outcome())
    forged["phase_reward_sums"] = [50.0 - 5e-11, 1000.0]
    forged["reward_sum"] = 1050.0 - 5e-11
    forged["mean_reward"] = forged["reward_sum"] / 4000
    forged["regret_sum"] = 4000.0 - forged["reward_sum"]
    for name in ("initial_a", "return_a"):
        forged["windows"][name] = _window(25.0 + 1e-12, 50, 1.0)
    with pytest.raises(ValueError, match="windows exceed"):
        _validate_switching(forged)
