"""``segment_mse`` tail-fraction domain gate."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.streams.gauntlet import segment_mse

pytestmark = pytest.mark.unit


def test_segment_mse_keeps_valid_tail_fractions() -> None:
    errors = jnp.asarray([0.0] * 5 + [10.0] * 5, dtype=jnp.float32)
    assert float(segment_mse(errors, 0, 10, tail_frac=0.5)) == pytest.approx(10.0)
    assert float(segment_mse(errors, 0, 10, tail_frac=1.0)) == pytest.approx(5.0)
    assert float(segment_mse(errors, 0, 10, tail_frac=1)) == pytest.approx(5.0)
    # 1.0 - 1e-17 rounds to 1.0 in float64; the tail must still contain
    # the final step rather than being empty (NaN mean).
    assert float(segment_mse(errors, 0, 10, tail_frac=1e-17)) == pytest.approx(10.0)


@pytest.mark.parametrize(
    "tail_frac",
    [0.0, -0.5, 1.5, 2.0, float("nan"), float("inf"), float("-inf"), True, False, "0.5"],
)
def test_segment_mse_rejects_tail_fraction_outside_unit_interval(
    tail_frac: object,
) -> None:
    errors = jnp.asarray([0.0] * 5 + [10.0] * 5, dtype=jnp.float32)
    with pytest.raises(ValueError, match="tail_frac"):
        segment_mse(errors, 0, 10, tail_frac=tail_frac)  # type: ignore[arg-type]
