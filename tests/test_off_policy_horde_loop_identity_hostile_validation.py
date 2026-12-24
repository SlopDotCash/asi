"""Hostile learner/state identities for off-policy Horde loop runners."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework import DemonType, GVFSpec, create_horde_spec
from alberta_framework.core import off_policy_horde as oph

OBS = jnp.zeros((2, 5), dtype=jnp.float32)
CUM = jnp.zeros((2, 3), dtype=jnp.float32)
RHOS = jnp.ones((2, 3), dtype=jnp.float32)
KEYS = jr.split(jr.key(0), 2)


def _learner():
    spec = create_horde_spec(
        [
            GVFSpec(name=f"d{i}", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0,
                    cumulant_index=i)
            for i in range(3)
        ]
    )
    return oph.OffPolicyHordeLearner(spec, hidden_sizes=(4,), sparsity=0.0)


@pytest.mark.parametrize("hostile", [None, 5, "learner", {}, []])
def test_loop_rejects_hostile_learner_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"learner must be an exact OffPolicyHordeLearner"):
        oph.run_off_policy_horde_learning_loop(hostile, None, OBS, CUM, OBS, RHOS)


@pytest.mark.parametrize("hostile", [None, 5, "state", {}, []])
def test_loop_rejects_hostile_state_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"state must be a MultiHeadMLPState"):
        oph.run_off_policy_horde_learning_loop(_learner(), hostile, OBS, CUM, OBS, RHOS)


@pytest.mark.parametrize("hostile", [None, 5, "learner", {}, []])
def test_batched_loop_rejects_hostile_learner_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"learner must be an exact OffPolicyHordeLearner"):
        oph.run_off_policy_horde_learning_loop_batched(hostile, OBS, CUM, OBS, RHOS, KEYS)


@pytest.mark.parametrize("hostile", [None, 5, "obs", [[0.0] * 5], {}])
def test_batched_loop_rejects_hostile_observations_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"observations must be a JAX array"):
        oph.run_off_policy_horde_learning_loop_batched(
            _learner(), hostile, CUM, OBS, RHOS, KEYS
        )


def test_valid_loop_still_runs() -> None:
    learner = _learner()
    result = oph.run_off_policy_horde_learning_loop(
        learner, learner.init(5, jr.key(0)), OBS, CUM, OBS, RHOS
    )
    assert result.td_errors.shape == (2, 3)


def test_batched_loop_rejects_rank_one_observations() -> None:
    with pytest.raises(ValueError, match=r"observations must have shape"):
        oph.run_off_policy_horde_learning_loop_batched(
            _learner(), jnp.zeros((2,), dtype=jnp.float32), CUM, OBS, RHOS, KEYS
        )
