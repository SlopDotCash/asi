"""TDStream truncation must not consume a discarded policy draw in V(s) mode."""

from __future__ import annotations

import gymnasium
import numpy as np
import pytest

from alberta_framework.streams.gymnasium import TDStream

pytestmark = pytest.mark.unit


class _TruncatingEnv:
    """Every step truncates; the next observation is a fixed marker."""

    observation_space = gymnasium.spaces.Box(
        low=-10.0, high=10.0, shape=(2,), dtype=np.float32
    )
    action_space = gymnasium.spaces.Discrete(2)

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, object]]:
        del seed
        return np.asarray((1.0, 2.0), dtype=np.float32), {}

    def step(
        self, action: object
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        del action
        return np.asarray((3.0, 4.0), dtype=np.float32), 1.0, False, True, {}


def test_truncated_value_bootstrap_does_not_call_policy_for_discarded_action() -> None:
    calls = 0

    def policy(_obs: object) -> int:
        nonlocal calls
        calls += 1
        return 0

    stream = TDStream(
        _TruncatingEnv(),  # type: ignore[arg-type]
        policy=policy,
        gamma=0.5,
        include_action_in_features=False,
    )
    stream.update_value_function(lambda obs: float(obs[0]))

    timestep = next(stream)

    # Only the action actually taken is sampled. The truncated V(s)
    # bootstrap (1.0 + 0.5 * 3.0) needs no next action, and the reset
    # would discard one, shifting later exploration draws.
    assert calls == 1
    assert float(timestep.target[0]) == pytest.approx(2.5)

    next(stream)
    assert calls == 2


def test_truncated_q_bootstrap_still_samples_next_action() -> None:
    calls = 0
    seen_lengths: list[int] = []

    def policy(_obs: object) -> int:
        nonlocal calls
        calls += 1
        return 1

    stream = TDStream(
        _TruncatingEnv(),  # type: ignore[arg-type]
        policy=policy,
        gamma=0.5,
        include_action_in_features=True,
    )

    def value_fn(features: object) -> float:
        seen_lengths.append(len(features))  # type: ignore[arg-type]
        return 2.0

    stream.update_value_function(value_fn)
    timestep = next(stream)

    # SARSA Q(s, a) bootstrap is defined by the sampled next action.
    assert calls == 2
    assert seen_lengths == [3]
    assert float(timestep.target[0]) == pytest.approx(2.0)
