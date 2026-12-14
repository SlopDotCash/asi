"""Hostile horde/state identities for Horde learning-loop runners."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework import DemonType, GVFSpec, create_horde_spec
from alberta_framework.core import horde as h

OBS = jnp.zeros((2, 5), dtype=jnp.float32)
CUM = jnp.zeros((2, 3), dtype=jnp.float32)
KEYS = jr.split(jr.key(0), 2)


def _spec():
    return create_horde_spec(
        [
            GVFSpec(name=f"d{i}", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0,
                    cumulant_index=i)
            for i in range(3)
        ]
    )


def _horde():
    return h.HordeLearner(horde_spec=_spec(), hidden_sizes=(4,), sparsity=0.0)


def _mixed():
    return h.MixedHorde(horde_spec=_spec(), hidden_sizes=(4,), sparsity=0.0)


STATE_CALLS = [
    (h.run_horde_learning_loop, _horde, "HordeLearner", "MultiHeadMLPState"),
    (h.run_mixed_horde_learning_loop, _mixed, "MixedHorde", "MixedHordeState"),
    (h.run_horde_learning_loop_final_state, _horde, "HordeLearner", "MultiHeadMLPState"),
]


@pytest.mark.parametrize(("fn", "make", "cls", "state_cls"), STATE_CALLS)
@pytest.mark.parametrize("hostile", [None, 5, "horde", {}, []])
def test_loop_rejects_hostile_horde_identity(fn, make, cls, state_cls, hostile) -> None:
    with pytest.raises(TypeError, match=rf"horde must be an exact {cls}"):
        fn(hostile, None, OBS, CUM, OBS)


@pytest.mark.parametrize(("fn", "make", "cls", "state_cls"), STATE_CALLS)
@pytest.mark.parametrize("hostile", [None, 5, "state", {}, []])
def test_loop_rejects_hostile_state_identity(fn, make, cls, state_cls, hostile) -> None:
    with pytest.raises(TypeError, match=rf"state must be an exact {state_cls}"):
        fn(make(), hostile, OBS, CUM, OBS)


@pytest.mark.parametrize("hostile", [None, 5, "horde", {}, []])
def test_batched_loop_rejects_hostile_horde_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"horde must be an exact HordeLearner"):
        h.run_horde_learning_loop_batched(hostile, OBS, CUM, OBS, KEYS)


def test_valid_horde_loop_still_runs() -> None:
    horde = _horde()
    result = h.run_horde_learning_loop(horde, horde.init(5, jr.key(0)), OBS, CUM, OBS)
    assert result.td_errors.shape == (2, 3)
