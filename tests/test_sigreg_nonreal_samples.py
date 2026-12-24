"""SIGReg inputs must be real numeric arrays, not silently coerced values."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.core.sigreg import (
    epps_pulley_gaussian_statistic,
    sliced_sigreg_loss,
)


def test_epps_pulley_rejects_complex_samples_instead_of_dropping_imaginary_part() -> None:
    with pytest.raises(ValueError, match="samples must contain real numeric values"):
        epps_pulley_gaussian_statistic(jnp.asarray([1.0 + 100.0j, -1.0 + 100.0j]))


def test_sliced_sigreg_rejects_complex_embeddings_and_directions() -> None:
    directions = jnp.eye(2, dtype=jnp.float32)
    with pytest.raises(ValueError, match="embeddings must contain real numeric values"):
        sliced_sigreg_loss(jnp.asarray([[1.0 + 1.0j, 0.0], [0.0, 1.0]]), directions)
    embeddings = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    with pytest.raises(ValueError, match="directions must contain real numeric values"):
        sliced_sigreg_loss(embeddings, jnp.asarray([[1.0 + 1.0j, 0.0]]))


def test_epps_pulley_rejects_boolean_samples() -> None:
    with pytest.raises(ValueError, match="samples must contain real numeric values"):
        epps_pulley_gaussian_statistic(jnp.asarray([True, False]))


def test_epps_pulley_still_accepts_real_integer_and_float_samples() -> None:
    statistic = epps_pulley_gaussian_statistic(jnp.asarray([-1, 0, 1]))
    assert bool(jnp.isfinite(statistic))
