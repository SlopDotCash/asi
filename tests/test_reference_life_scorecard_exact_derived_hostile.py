"""Hostile exact-identity binding for scorecard derived leaves.

The streaming producer accumulates reward and oracle sums from ``0.0``
and derives each mean, regret sum, and visit rate by one float
operation from those sums.  The validators bound the claimed leaves to
their recomputes with ``math.isclose`` at 1e-12 and read them through a
number gate that accepts int spellings, so a mean moved by 5e-13, an
int ``17`` for ``17.0``, or a ``-0.0`` regret validated and minted a
second canonical-JSON digest for identical evidence.  The oracle sum
was bound to ``fsum(count * oracle)``, which rounds differently from
the producer's per-event accumulation for non-dyadic oracle rewards.

These tests refuse the forgeries at the window validator and at the
exact helpers, and keep genuine producer evidence valid: randomized
producer windows validate unchanged, and the sequential oracle
recompute reproduces the producer's accumulated oracle sum exactly.
"""

from __future__ import annotations

import copy
import math
import random

import pytest

from alberta_framework.benchmarks.reference_life_scorecard import (
    StreamingRunSummary,
    _exact_floats_equal,
    _sequential_oracle_sum,
    _validate_metric_window,
    _Window,
    canonical_json_bytes,
)

pytestmark = pytest.mark.unit


def _producer_window() -> dict[str, object]:
    window = _Window(start=0, stop=24)
    for index in range(24):
        window.observe(index, 1.0 if index < 17 else 0.0, 1.0)
    return window.payload()


def _check(payload: dict[str, object]) -> float:
    return _validate_metric_window(
        payload,
        event_count=24,
        oracle_reward=1.0,
        minimum_reward=0.0,
        maximum_reward=1.0,
        reward_values=(0.0, 1.0),
        path="window",
    )


def test_genuine_producer_window_validates() -> None:
    assert _check(_producer_window()) == 17.0


def test_within_tolerance_mean_forgery_is_refused() -> None:
    forged = copy.deepcopy(_producer_window())
    forged["mean_reward"] = float(forged["mean_reward"]) + 5e-13
    with pytest.raises(ValueError, match="mean_reward is inconsistent"):
        _check(forged)
    forged = copy.deepcopy(_producer_window())
    forged["mean_reward"] = math.nextafter(float(forged["mean_reward"]), 1.0)
    with pytest.raises(ValueError, match="mean_reward is inconsistent"):
        _check(forged)


def test_int_spelling_of_producer_float_is_refused() -> None:
    forged = copy.deepcopy(_producer_window())
    forged["reward_sum"] = 17
    with pytest.raises(ValueError, match="must be a finite number"):
        _check(forged)
    forged = copy.deepcopy(_producer_window())
    forged["mean_oracle_regret"] = 0
    forged["mean_reward"] = 1.0
    forged["reward_sum"] = 24.0
    with pytest.raises(ValueError, match="must be a finite number"):
        _check(forged)


def test_negative_zero_spellings_are_refused() -> None:
    forged = copy.deepcopy(_producer_window())
    forged["reward_sum"] = 24.0
    forged["mean_reward"] = 1.0
    forged["mean_oracle_regret"] = -0.0
    with pytest.raises(ValueError, match="must be a finite number"):
        _check(forged)
    forged = copy.deepcopy(_producer_window())
    forged["reward_sum"] = -0.0
    forged["mean_reward"] = -0.0
    forged["mean_oracle_regret"] = 1.0
    with pytest.raises(ValueError, match="must be a finite number"):
        _check(forged)


def test_respellings_would_mint_a_second_digest() -> None:
    genuine = _producer_window()
    assert canonical_json_bytes(genuine) != canonical_json_bytes(
        {**genuine, "reward_sum": 17}
    )
    assert canonical_json_bytes({"a": 0.0}) != canonical_json_bytes({"a": -0.0})


def test_randomized_genuine_windows_validate_unchanged() -> None:
    rng = random.Random(20261217)
    for _ in range(200):
        count = rng.randint(1, 200)
        oracle = rng.choice([1.0, 0.9, 0.75])
        window = _Window(start=0, stop=count)
        for index in range(count):
            window.observe(index, rng.choice([0.0, 1.0]), oracle)
        payload = window.payload()
        _validate_metric_window(
            payload,
            event_count=count,
            oracle_reward=oracle,
            minimum_reward=0.0,
            maximum_reward=1.0,
            reward_values=(0.0, 1.0),
            path="window",
        )
        assert _exact_floats_equal(
            float(payload["mean_reward"]), float(payload["reward_sum"]) / count
        )


def test_sequential_oracle_sum_reproduces_producer_accumulation() -> None:
    rng = random.Random(7)
    for _ in range(100):
        phase_length = rng.randint(1, 50)
        horizon = rng.randint(2 * phase_length + 1, 400)
        oracles = [rng.choice([1 / 3, 0.9, 2 / 7, 1.0]) for _ in range(2)]
        summary = StreamingRunSummary.for_switching(
            horizon=horizon,
            phase_length=phase_length,
            post_switch_window=1,
        )
        for index in range(horizon):
            phase = (index // phase_length) % 2
            summary.observe(
                reward=0.0,
                oracle_reward=oracles[phase],
                parameters_changed=False,
                regime_id=phase,
                next_state_index=index % 2,
            )
        payload = summary.finalize()
        expected = _sequential_oracle_sum(
            oracles, phase_length=phase_length, count=horizon
        )
        assert _exact_floats_equal(float(payload["oracle_reward_sum"]), expected)
        assert _exact_floats_equal(
            float(payload["regret_sum"]),
            float(payload["oracle_reward_sum"]) - float(payload["reward_sum"]),
        )
