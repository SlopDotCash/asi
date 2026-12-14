"""Hostile agent/state/step identities for SARSA runners."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core import sarsa as s

OBS = jnp.zeros((2, 3), dtype=jnp.float32)
REW = jnp.zeros((2,), dtype=jnp.float32)
TERM = jnp.zeros((2,), dtype=jnp.float32)


def _agent():
    return s.SARSAAgent(s.SARSAConfig(n_actions=2), hidden_sizes=(4,), sparsity=0.0)


ARRAY_CALLS = [s.run_sarsa_from_arrays, s.run_sarsa_from_arrays_final_state]


@pytest.mark.parametrize("fn", ARRAY_CALLS)
@pytest.mark.parametrize("hostile", [None, 5, "agent", {}, []])
def test_array_runner_rejects_hostile_agent(fn, hostile) -> None:
    with pytest.raises(TypeError, match=r"agent must be an exact SARSAAgent"):
        fn(hostile, None, OBS, REW, TERM, OBS)


@pytest.mark.parametrize("fn", ARRAY_CALLS)
@pytest.mark.parametrize("hostile", [None, 5, "state", {}, []])
def test_array_runner_rejects_hostile_state(fn, hostile) -> None:
    with pytest.raises(TypeError, match=r"state must be an exact SARSAState"):
        fn(_agent(), hostile, OBS, REW, TERM, OBS)


class _Env:
    def reset(self):
        return [0.0, 0.0, 0.0], {}

    def step(self, action):
        return [0.0, 0.0, 0.0], 1.0, True, False, {}


class _SentinelEnv:
    """Reset must never be reached when an identity/step gate fires first."""

    def reset(self):
        raise RuntimeError("env reset reached")

    def step(self, action):
        raise RuntimeError("env step reached")


@pytest.mark.parametrize("hostile", [None, 5, "agent", {}])
def test_episode_rejects_hostile_agent_before_env_reset(hostile) -> None:
    with pytest.raises(TypeError, match=r"agent must be an exact SARSAAgent"):
        s.run_sarsa_episode(hostile, None, _SentinelEnv(), max_steps=3)


@pytest.mark.parametrize("hostile", [None, 5, "state", {}])
def test_continuing_rejects_hostile_state_before_env_reset(hostile) -> None:
    with pytest.raises(TypeError, match=r"state must be an exact SARSAState"):
        s.run_sarsa_continuing(_agent(), hostile, _SentinelEnv(), num_steps=3)


@pytest.mark.parametrize("hostile_steps", [0, -1, True, 2.5, "3", None, 2**31])
def test_episode_rejects_hostile_max_steps(hostile_steps) -> None:
    agent = _agent()
    with pytest.raises(ValueError, match=r"max_steps must be an integer"):
        s.run_sarsa_episode(
            agent, agent.init(3, jr.key(0)), _SentinelEnv(), max_steps=hostile_steps
        )


@pytest.mark.parametrize("hostile_steps", [0, -1, True, 2.5, "3", None, 2**31])
def test_continuing_rejects_hostile_num_steps(hostile_steps) -> None:
    agent = _agent()
    with pytest.raises(ValueError, match=r"num_steps must be an integer"):
        s.run_sarsa_continuing(
            agent, agent.init(3, jr.key(0)), _SentinelEnv(), num_steps=hostile_steps
        )


@pytest.mark.parametrize("hostile_env", [None, 5, "env", {}, object()])
def test_episode_rejects_hostile_env(hostile_env) -> None:
    agent = _agent()
    with pytest.raises(ValueError, match=r"env must provide callable reset and step"):
        s.run_sarsa_episode(agent, agent.init(3, jr.key(0)), hostile_env, max_steps=3)


def test_valid_episode_still_runs() -> None:
    agent = _agent()
    result = s.run_sarsa_episode(agent, agent.init(3, jr.key(0)), _Env(), max_steps=3)
    assert result.num_steps == 1
    assert result.total_reward == 1.0
