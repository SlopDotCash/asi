"""Endpoint interpolation must not be poisoned by the zero-weight input."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from alberta_framework.benchmarks.ipmnist_gradual import (
    input_interpolation,
    input_interpolation_transaction,
)


def test_alpha_zero_returns_old_even_if_new_is_nonfinite() -> None:
    old = jnp.array([1.0, -2.0], dtype=jnp.float32)
    new = jnp.array([jnp.inf, jnp.nan], dtype=jnp.float32)
    np.testing.assert_array_equal(input_interpolation(old, new, 0.0), old)
    safe, valid = input_interpolation_transaction(old, new, 0.0)
    assert bool(valid)
    np.testing.assert_array_equal(safe, old)


def test_alpha_one_returns_new_even_if_old_is_nonfinite() -> None:
    old = jnp.array([jnp.inf, jnp.nan], dtype=jnp.float32)
    new = jnp.array([3.0, 4.0], dtype=jnp.float32)
    np.testing.assert_array_equal(input_interpolation(old, new, 1.0), new)
    safe, valid = input_interpolation_transaction(old, new, 1.0)
    assert bool(valid)
    np.testing.assert_array_equal(safe, new)


def test_interior_alpha_still_rejects_nonfinite_inputs() -> None:
    safe, valid = input_interpolation_transaction(
        jnp.array([1.0], dtype=jnp.float32),
        jnp.array([jnp.inf], dtype=jnp.float32),
        0.5,
    )
    assert not bool(valid)
    np.testing.assert_array_equal(safe, jnp.zeros((1,), dtype=jnp.float32))
