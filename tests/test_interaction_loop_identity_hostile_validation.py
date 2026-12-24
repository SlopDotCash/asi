"""Hostile learner/state/array identities for interaction-feature runners."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core import interaction_features as intf

OBS = jnp.zeros((2, 4), dtype=jnp.float32)
TGT = jnp.zeros((2, 1), dtype=jnp.float32)


def _learner():
    return intf.FixedBudgetInteractionLearner(n_features=4, n_tasks=1)


@pytest.mark.parametrize("hostile", [None, 5, "learner", {}, []])
def test_arrays_rejects_hostile_learner_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"learner must be an exact FixedBudgetInteractionLearner"):
        intf.run_interaction_feature_arrays(hostile, None, OBS, TGT)


@pytest.mark.parametrize("hostile", [None, 5, "state", {}, []])
def test_arrays_rejects_hostile_state_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"state must be an exact InteractionFeatureState"):
        intf.run_interaction_feature_arrays(_learner(), hostile, OBS, TGT)


@pytest.mark.parametrize("hostile", [None, 5, "obs", [[0.0] * 4], {}])
def test_arrays_rejects_hostile_observations_identity(hostile) -> None:
    learner = _learner()
    with pytest.raises(TypeError, match=r"observations must be a JAX array"):
        intf.run_interaction_feature_arrays(
            learner, learner.init(4, jr.key(0)), hostile, TGT
        )


def test_arrays_rejects_mismatched_targets_length() -> None:
    learner = _learner()
    with pytest.raises(ValueError, match=r"targets must share the same leading length"):
        intf.run_interaction_feature_arrays(
            learner, learner.init(4, jr.key(0)), OBS, jnp.zeros((3, 1), dtype=jnp.float32)
        )


@pytest.mark.parametrize("hostile", [None, 5, "learner", {}])
def test_loop_rejects_hostile_learner_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"learner must be an exact FixedBudgetInteractionLearner"):
        intf.run_interaction_feature_loop(hostile, None, 2, jr.key(0))


@pytest.mark.parametrize("hostile", [5, "state", {}, []])
def test_loop_rejects_hostile_learner_state_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"learner_state must be an exact InteractionFeatureState"):
        intf.run_interaction_feature_loop(_learner(), None, 2, jr.key(0), learner_state=hostile)


@pytest.mark.parametrize("hostile", [None, 5, "learner", {}])
def test_save_checkpoint_rejects_hostile_learner_identity(hostile, tmp_path) -> None:
    with pytest.raises(TypeError, match=r"learner must be an exact FixedBudgetInteractionLearner"):
        intf.save_interaction_feature_checkpoint(
            hostile, None, tmp_path / "ckpt", feature_dim=4
        )


def test_valid_arrays_still_runs() -> None:
    learner = _learner()
    result = intf.run_interaction_feature_arrays(
        learner, learner.init(4, jr.key(0)), OBS, TGT
    )
    assert result.metrics.shape[0] == 2
