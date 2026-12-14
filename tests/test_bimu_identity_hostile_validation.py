"""Hostile config/key identities for BiMU schedule and sampling helpers."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.benchmarks import bimu

X = jnp.zeros((2, 2), dtype=jnp.float32)


class _FakeConfig:
    n_tasks = 2
    input_dim = 3


@pytest.mark.parametrize("hostile", [None, 5, "config", {}, [], _FakeConfig()])
def test_build_task_schedule_rejects_hostile_config_identity(hostile) -> None:
    with pytest.raises(ValueError, match=r"config must be a BiMUConfig"):
        bimu.build_task_schedule(hostile, seed=0)


@pytest.mark.parametrize("hostile_key", [None, 5, "key", {}, [], jnp.zeros((2,), dtype=jnp.uint32)])
def test_sample_binary_weights_rejects_hostile_key_identity(hostile_key) -> None:
    with pytest.raises(ValueError, match=r"key must be a typed scalar threefry2x32 key"):
        bimu.sample_binary_weights(X, hostile_key)


@pytest.mark.parametrize("hostile_key", [None, 5, "key", {}, []])
def test_concrete_binary_weights_rejects_hostile_key_identity(hostile_key) -> None:
    with pytest.raises(ValueError, match=r"key must be a typed scalar threefry2x32 key"):
        bimu.concrete_binary_weights(X, hostile_key, temperature=1.0)


def test_valid_schedule_and_sampling_still_run() -> None:
    config = bimu.BiMUConfig(input_dim=3, n_tasks=5)
    schedule = bimu.build_task_schedule(config, seed=0)
    assert len(schedule) == 5
    assert all(sorted(task) == [0, 1, 2] for task in schedule)
    key = jr.key(17)
    assert set(bimu.sample_binary_weights(X, key).flatten().tolist()) <= {-1.0, 1.0}
    assert bool(jnp.all(jnp.abs(bimu.concrete_binary_weights(X, key, temperature=0.7)) < 1.0))
