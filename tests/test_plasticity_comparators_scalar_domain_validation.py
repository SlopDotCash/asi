"""Numeric-domain validation for plasticity comparator kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.benchmarks.plasticity_comparators import (
    effective_rank,
    intentional_td_step_size,
    intentional_trace_step_size,
)


@pytest.mark.parametrize("epsilon", [1.0, 2.0])
def test_effective_rank_rejects_probability_floor_at_or_above_one(epsilon) -> None:
    with pytest.raises(ValueError, match="epsilon must lie in"):
        effective_rank(jnp.eye(3), epsilon=epsilon)


def test_effective_rank_valid_epsilon_unchanged() -> None:
    assert float(effective_rank(jnp.eye(3))) == pytest.approx(3.0)


def test_intentional_td_rejects_negative_diagonal_scale() -> None:
    with pytest.raises(ValueError, match="diagonal_scale must"):
        intentional_td_step_size(
            jnp.ones(3), intended_fraction=0.5, diagonal_scale=-jnp.ones(3)
        )
    with pytest.raises(ValueError, match="diagonal_scale must"):
        intentional_td_step_size(
            jnp.ones(3),
            intended_fraction=0.5,
            diagonal_scale=jnp.asarray([1.0, -1.0, 1.0]),
        )


def test_intentional_trace_rejects_negative_scale_or_energy() -> None:
    with pytest.raises(ValueError, match="diagonal_scale must"):
        intentional_trace_step_size(
            jnp.ones(3),
            -jnp.ones(3),
            intended_fraction=0.5,
            discounted_gradient_energy=jnp.asarray(1.0),
        )
    with pytest.raises(ValueError, match="discounted_gradient_energy must"):
        intentional_trace_step_size(
            jnp.ones(3),
            jnp.ones(3),
            intended_fraction=0.5,
            discounted_gradient_energy=jnp.asarray(-1.0),
        )
    # Both negative must not cancel into a plausible positive denominator.
    with pytest.raises(ValueError, match="must"):
        intentional_trace_step_size(
            jnp.ones(3),
            -jnp.ones(3),
            intended_fraction=0.5,
            discounted_gradient_energy=jnp.asarray(-1.0),
        )


def test_intentional_valid_inputs_unchanged_and_jit_nan() -> None:
    assert float(
        intentional_td_step_size(jnp.ones(3), intended_fraction=0.5)
    ) == pytest.approx(0.5 / 3.0)
    traced = jax.jit(
        lambda scale: intentional_td_step_size(
            jnp.ones(3), intended_fraction=0.5, diagonal_scale=scale
        )
    )(-jnp.ones(3))
    assert np.isnan(float(traced))
