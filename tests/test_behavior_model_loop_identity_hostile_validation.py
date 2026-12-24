"""Hostile model/state/array identities for the behavior-model array runner."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core import behavior_model as bm

OBS = jnp.zeros((2, 3), dtype=jnp.float32)
ACT = jnp.zeros((2,), dtype=jnp.int32)


def _model():
    return bm.BehaviorModel(bm.BehaviorModelConfig(n_actions=2))


@pytest.mark.parametrize("hostile", [None, 5, "model", {}, []])
def test_runner_rejects_hostile_model_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"model must be an exact BehaviorModel"):
        bm.run_behavior_model_from_arrays(hostile, None, OBS, ACT)


@pytest.mark.parametrize("hostile", [None, 5, "state", {}, []])
def test_runner_rejects_hostile_state_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"state must be an exact BehaviorModelState"):
        bm.run_behavior_model_from_arrays(_model(), hostile, OBS, ACT)


@pytest.mark.parametrize("hostile", [None, 5, "obs", [[0.0, 0.0, 0.0]], {}])
def test_runner_rejects_hostile_observations_identity(hostile) -> None:
    model = _model()
    with pytest.raises(TypeError, match=r"observations must be a trusted array"):
        bm.run_behavior_model_from_arrays(model, model.init(3, jr.key(0)), hostile, ACT)


def test_valid_runner_still_runs() -> None:
    model = _model()
    result = bm.run_behavior_model_from_arrays(model, model.init(3, jr.key(0)), OBS, ACT)
    assert result.losses.shape == (2,)
