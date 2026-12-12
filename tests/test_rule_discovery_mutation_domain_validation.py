"""Numeric-domain validation for rule-discovery mutation helpers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from alberta_framework.benchmarks import rule_discovery as rd


def _key():
    return jr.key(0)


def _genome(value: float = 0.5):
    return jnp.full((rd.GENOME_SIZE,), value, dtype=jnp.float32)


@pytest.mark.parametrize("prob", [-1.0, 2.0, float("nan"), float("inf"), True, "0.15"])
def test_mutate_rejects_out_of_domain_flag_flip_prob(prob) -> None:
    with pytest.raises(ValueError, match="flag_flip_prob must lie in"):
        rd.mutate(_key(), _genome(), flag_flip_prob=prob)


@pytest.mark.parametrize("sigma", [-0.15, float("nan"), float("inf"), True, "0.15"])
def test_mutate_rejects_out_of_domain_sigma(sigma) -> None:
    with pytest.raises(ValueError, match="sigma must lie in"):
        rd.mutate(_key(), _genome(), sigma=sigma)


@pytest.mark.parametrize(
    "genome",
    [
        jnp.zeros(3),
        jnp.full((rd.GENOME_SIZE,), jnp.nan),
        jnp.full((rd.GENOME_SIZE,), 2.0),
        jnp.full((rd.GENOME_SIZE,), -0.5),
        jnp.zeros(rd.GENOME_SIZE, dtype=jnp.int32),
        [0.5] * rd.GENOME_SIZE,
        "genome",
    ],
)
def test_mutate_rejects_hostile_genome(genome) -> None:
    with pytest.raises(ValueError, match="genome must"):
        rd.mutate(_key(), genome)


@pytest.mark.parametrize(
    "first,second",
    [
        (jnp.zeros(3), jnp.ones(3)),
        (_genome(), jnp.ones(3)),
        (_genome(), jnp.full((rd.GENOME_SIZE,), jnp.inf)),
        ([0.5] * rd.GENOME_SIZE, _genome()),
    ],
)
def test_crossover_rejects_hostile_parents(first, second) -> None:
    with pytest.raises(ValueError, match="must"):
        rd.crossover(_key(), first, second)


@pytest.mark.parametrize(
    "key",
    [jnp.zeros(2, dtype=jnp.uint32), jnp.zeros((), dtype=jnp.uint32), 0, "key", None],
)
def test_search_helpers_reject_non_threefry_keys(key) -> None:
    with pytest.raises(ValueError, match="key must be"):
        rd.mutate(key, _genome())
    with pytest.raises(ValueError, match="key must be"):
        rd.crossover(key, _genome(), _genome())
    with pytest.raises(ValueError, match="key must be"):
        rd.random_genomes(key, 2)


def test_valid_mutation_helpers_unchanged() -> None:
    mutated = np.asarray(rd.mutate(_key(), _genome(), flag_flip_prob=0.0, sigma=0.0))
    expected = np.full(rd.GENOME_SIZE, 0.5, dtype=np.float32)
    expected[: rd._N_FLAGS] = 0.0  # flags threshold at 0.5
    np.testing.assert_array_equal(mutated, expected)
    crossed = np.asarray(rd.crossover(_key(), _genome(0.0), _genome(1.0)))
    assert set(np.unique(crossed)) <= {0.0, 1.0}
    randoms = np.asarray(rd.random_genomes(_key(), 4))
    assert randoms.shape == (4, rd.GENOME_SIZE)
    assert np.all((randoms >= 0.0) & (randoms <= 1.0))
    # NumPy genomes (champion-form path) stay accepted.
    np_genome = np.full(rd.GENOME_SIZE, 0.5, dtype=np.float32)
    assert np.asarray(rd.mutate(_key(), np_genome, sigma=0.0)).shape == (rd.GENOME_SIZE,)
    assert jax is not None
