"""Hostile model/state identities for world-model learning-loop runners."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core import world_model as wm

OBS = jnp.zeros((2, 3), dtype=jnp.float32)
ACT = jnp.zeros((2,), dtype=jnp.int32)
REW = jnp.zeros((2,), dtype=jnp.float32)


def _ac_model():
    return wm.ActionConditionedWorldModel(
        wm.ActionConditionedWorldModelConfig(observation_dim=3, n_actions=2, hidden_sizes=(4,),
                                             sparsity=0.0)
    )


def _model():
    return wm.OneStepWorldModel(
        wm.WorldModelConfig(observation_dim=3, n_actions=2, hidden_sizes=(4,), sparsity=0.0)
    )


CALLS = [
    (wm.run_action_conditioned_world_model_learning_loop, _ac_model,
     "ActionConditionedWorldModel", "ActionConditionedWorldModelState"),
    (wm.run_world_model_learning_loop, _model, "OneStepWorldModel", "WorldModelState"),
]


@pytest.mark.parametrize(("fn", "make", "cls", "state_cls"), CALLS)
@pytest.mark.parametrize("hostile", [None, 5, "model", {}, []])
def test_runner_rejects_hostile_model_identity(fn, make, cls, state_cls, hostile) -> None:
    with pytest.raises(TypeError, match=rf"model must be an exact {cls}"):
        fn(hostile, None, OBS, ACT, REW, OBS)


@pytest.mark.parametrize(("fn", "make", "cls", "state_cls"), CALLS)
@pytest.mark.parametrize("hostile", [None, 5, "state", {}, []])
def test_runner_rejects_hostile_state_identity(fn, make, cls, state_cls, hostile) -> None:
    with pytest.raises(TypeError, match=rf"state must be an exact {state_cls}"):
        fn(make(), hostile, OBS, ACT, REW, OBS)


def test_valid_world_model_runner_still_runs() -> None:
    model = _model()
    result = wm.run_world_model_learning_loop(model, model.init(jr.key(0)), OBS, ACT, REW, OBS)
    assert result.reward_errors.shape == (2,)
