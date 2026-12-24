"""Hostile key/active identities for init_dream_rollout_state."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from alberta_framework.core import dreaming as mod


@pytest.mark.parametrize("hostile", [None, 5, "key", {}, [1, 2], jnp.zeros(2)])
def test_init_rejects_hostile_key(hostile) -> None:
    with pytest.raises(TypeError, match=r"key must be an exact scalar PRNG key"):
        mod.init_dream_rollout_state(jnp.zeros(2), hostile)


@pytest.mark.parametrize("hostile", ["yes", 1, 0, None, [], jnp.array(True)])
def test_init_rejects_non_bool_active(hostile) -> None:
    with pytest.raises(TypeError, match=r"active must be an exact bool"):
        mod.init_dream_rollout_state(jnp.zeros(2), jax.random.key(0), active=hostile)


def test_init_valid_unchanged() -> None:
    state = mod.init_dream_rollout_state(jnp.zeros(2), jax.random.key(0), active=False)
    assert bool(state.active) is False
