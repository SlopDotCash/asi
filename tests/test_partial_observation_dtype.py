"""Masking must not change the wrapped observation dtype.

The sentinel was always materialized as float32, so ``jnp.where`` upcast a
float16 (or bfloat16) inner observation to float32: the wrapper silently
changed the stream's dtype contract while claiming only to hide channels.
"""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core.types import TimeStep
from alberta_framework.streams.partial_observation import (
    MaskMode,
    PartialObservationWrapper,
)


class _HalfStream:
    feature_dim = 2

    def init(self, key):
        return key

    def step(self, state, idx):
        return (
            TimeStep(
                observation=jnp.array([1.0, 2.0], dtype=jnp.float16),
                target=jnp.array([0.0], dtype=jnp.float16),
            ),
            state,
        )


def _wrapper(sentinel: float) -> PartialObservationWrapper:
    return PartialObservationWrapper(
        _HalfStream(),
        mode=MaskMode.FIXED,
        fixed_mask=jnp.array([True, False]),
        sentinel=sentinel,
    )


def test_masking_preserves_float16_observation_dtype() -> None:
    wrapper = _wrapper(0.5)
    timestep, _ = wrapper.step(wrapper.init(jr.key(0)), jnp.array(0))
    assert timestep.observation.dtype == jnp.float16
    assert [float(v) for v in timestep.observation] == [1.0, 0.5]


def test_sentinel_overflowing_observation_dtype_is_refused() -> None:
    wrapper = _wrapper(1e30)
    with pytest.raises(ValueError, match="sentinel"):
        wrapper.step(wrapper.init(jr.key(0)), jnp.array(0))
