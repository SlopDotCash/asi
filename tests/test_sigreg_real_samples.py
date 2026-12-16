"""SIGReg inputs must be real numbers, not complex or boolean aliases.

Casting straight to float32 silently discarded the imaginary part of
complex samples/embeddings/directions and read booleans as 1.0/0.0, so
the statistic scored data the caller never supplied.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.core.sigreg import (
    epps_pulley_gaussian_statistic,
    sliced_sigreg_loss,
)


def test_epps_pulley_rejects_complex_samples() -> None:
    with pytest.raises(ValueError, match="samples must contain real numbers"):
        epps_pulley_gaussian_statistic(jnp.asarray([0.0 + 1.0j, 1.0 - 2.0j]))


def test_epps_pulley_rejects_boolean_samples() -> None:
    with pytest.raises(ValueError, match="samples must contain real numbers"):
        epps_pulley_gaussian_statistic(jnp.asarray([True, False, True]))


def test_sliced_sigreg_rejects_complex_embeddings_and_directions() -> None:
    embeddings = jnp.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float32)
    directions = jnp.asarray([[1.0, 0.0]], dtype=jnp.float32)
    with pytest.raises(ValueError, match="embeddings must contain real numbers"):
        sliced_sigreg_loss(embeddings.astype(jnp.complex64), directions)
    with pytest.raises(ValueError, match="directions must contain real numbers"):
        sliced_sigreg_loss(embeddings, directions.astype(jnp.complex64))


def test_sliced_sigreg_rejects_boolean_embeddings() -> None:
    with pytest.raises(ValueError, match="embeddings must contain real numbers"):
        sliced_sigreg_loss(
            jnp.asarray([[True, False], [False, True]]),
            jnp.asarray([[1.0, 0.0]], dtype=jnp.float32),
        )


def test_real_samples_still_score() -> None:
    statistic = epps_pulley_gaussian_statistic(
        jnp.asarray([-1.0, 0.0, 1.0], dtype=jnp.float32)
    )
    assert bool(jnp.isfinite(statistic))
