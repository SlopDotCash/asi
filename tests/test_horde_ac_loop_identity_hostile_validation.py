"""Hostile agent/state identities for Horde actor-critic array runners."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework import DemonType, GVFSpec, create_horde_spec
from alberta_framework.core import horde_actor_critic as hac
from alberta_framework.core.horde import HordeLearner

OBS = jnp.zeros((2, 2), dtype=jnp.float32)
REW = jnp.zeros((2,), dtype=jnp.float32)
ACT = jnp.zeros((2,), dtype=jnp.int32)
CUM = jnp.zeros((2, 1), dtype=jnp.float32)


def _critic() -> HordeLearner:
    demons = [
        GVFSpec(name="value", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0,
                cumulant_index=-1)
    ]
    return HordeLearner(create_horde_spec(demons), hidden_sizes=(), use_layer_norm=False)


def _agent():
    return hac.HordeActorCriticAgent(hac.HordeActorCriticConfig(n_actions=2), critic=_critic())


def _nonlinear():
    return hac.NonlinearHordeActorCriticAgent(
        hac.NonlinearHordeActorCriticConfig(n_actions=2, hidden_sizes=(4,)), _critic()
    )


CALLS = [
    (hac.run_horde_actor_critic_from_arrays, _agent, (OBS, REW, OBS, ACT),
     "HordeActorCriticAgent", "HordeActorCriticState"),
    (hac.run_nonlinear_horde_actor_critic_from_arrays, _nonlinear, (OBS, REW, OBS, CUM),
     "NonlinearHordeActorCriticAgent", "NonlinearHordeActorCriticState"),
]


@pytest.mark.parametrize(("fn", "make", "rest", "cls", "state_cls"), CALLS)
@pytest.mark.parametrize("hostile", [None, 5, "agent", {}, []])
def test_runner_rejects_hostile_agent_identity(fn, make, rest, cls, state_cls, hostile) -> None:
    with pytest.raises(TypeError, match=rf"agent must be an exact {cls}"):
        fn(hostile, None, *rest)


@pytest.mark.parametrize(("fn", "make", "rest", "cls", "state_cls"), CALLS)
@pytest.mark.parametrize("hostile", [None, 5, "state", {}, []])
def test_runner_rejects_hostile_state_identity(fn, make, rest, cls, state_cls, hostile) -> None:
    with pytest.raises(TypeError, match=rf"state must be an exact {state_cls}"):
        fn(make(), hostile, *rest)


def test_valid_horde_ac_runner_still_runs() -> None:
    agent = _agent()
    state = agent.init(feature_dim=2, key=jr.key(0))
    result = hac.run_horde_actor_critic_from_arrays(agent, state, OBS, REW, OBS, ACT)
    assert result.td_errors.shape == (2,)
