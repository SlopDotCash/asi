"""Hostile learner/state identities for compositional-feature runners."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core import compositional_features as cf

OBS = jnp.zeros((2, 4), dtype=jnp.float32)
TGT = jnp.zeros((2, 1), dtype=jnp.float32)


def _learner():
    return cf.CompositionalFeatureLearner(n_features=4, n_tasks=1)


@pytest.mark.parametrize("hostile", [None, 5, "learner", {}, []])
def test_arrays_rejects_hostile_learner_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"learner must be an exact CompositionalFeatureLearner"):
        cf.run_compositional_arrays(hostile, None, OBS, TGT)


@pytest.mark.parametrize("hostile", [None, 5, "state", {}, []])
def test_arrays_rejects_hostile_state_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"state must be an exact CompositionalFeatureState"):
        cf.run_compositional_arrays(_learner(), hostile, OBS, TGT)


@pytest.mark.parametrize("hostile", [None, 5, "learner", {}])
def test_loop_rejects_hostile_learner_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"learner must be an exact CompositionalFeatureLearner"):
        cf.run_compositional_loop(hostile, None, 2, jr.key(0))


@pytest.mark.parametrize("hostile", [5, "state", {}, []])
def test_loop_rejects_hostile_learner_state_identity(hostile) -> None:
    with pytest.raises(
        TypeError, match=r"learner_state must be an exact CompositionalFeatureState"
    ):
        cf.run_compositional_loop(_learner(), None, 2, jr.key(0), learner_state=hostile)


def test_valid_arrays_still_runs() -> None:
    learner = _learner()
    result = cf.run_compositional_arrays(learner, learner.init(4, jr.key(0)), OBS, TGT)
    assert result.metrics.shape[0] == 2
