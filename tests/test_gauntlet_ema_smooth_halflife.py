"""Hostile halflife validation for gauntlet EMA smoothing."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.streams.gauntlet import ema_smooth

pytestmark = pytest.mark.unit


def test_ema_smooth_keeps_valid_halflives() -> None:
    values = jnp.asarray([0.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
    expected = jnp.asarray([0.0, 0.5, 0.75, 0.875], dtype=jnp.float32)
    assert bool(jnp.allclose(ema_smooth(values, halflife=1), expected))
    assert bool(jnp.allclose(ema_smooth(values, halflife=1.0), expected))


@pytest.mark.parametrize(
    "halflife",
    [0, 0.0, -1, -0.5, float("inf"), float("-inf"), float("nan"), True, False, "50"],
)
def test_ema_smooth_rejects_out_of_domain_halflife(halflife: object) -> None:
    values = jnp.asarray([0.0, 1.0], dtype=jnp.float32)
    with pytest.raises(ValueError, match="halflife"):
        ema_smooth(values, halflife=halflife)  # type: ignore[arg-type]
