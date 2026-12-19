"""Underflow regression for the Step 7 planning RMS reduction."""

import jax.numpy as jnp
import pytest

from alberta_framework.steps.step7 import _root_mean_square


@pytest.mark.parametrize("magnitude", [1e-25, 3e-23, 1e-30, 1e-42])
def test_root_mean_square_keeps_tiny_representable_magnitudes(magnitude: float) -> None:
    values = jnp.full((4,), magnitude, dtype=jnp.float32)
    assert float(_root_mean_square(values)) == pytest.approx(magnitude, rel=2e-3)


def test_root_mean_square_distinguishes_tiny_transition_magnitudes() -> None:
    smaller = _root_mean_square(jnp.full((4,), 1e-25, dtype=jnp.float32))
    larger = _root_mean_square(jnp.full((4,), 2e-25, dtype=jnp.float32))
    assert float(larger) > float(smaller) > 0.0


def test_root_mean_square_preserves_nonfinite_propagation() -> None:
    infinite = _root_mean_square(jnp.asarray([jnp.inf, 1.0], dtype=jnp.float32))
    assert float(infinite) == jnp.inf
    nan = _root_mean_square(jnp.asarray([jnp.nan, 1.0], dtype=jnp.float32))
    assert bool(jnp.isnan(nan))
