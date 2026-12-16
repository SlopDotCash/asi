"""Protocol T/H ceilings for the nexting RMSE companions.

``forward_view_returns`` rejects trajectories above the documented
10_000-step / 16-horizon protocol ceilings, but ``per_horizon_rmse`` and
``per_horizon_running_rmse`` accepted any ``(T, H)`` shape. The running
variant scans one window per step, so an unbounded ``T`` with
``window_size == T`` is quadratic work on an already-rejected trajectory.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from alberta_framework.utils.nexting import (
    _NEXTING_MAX_HORIZONS,
    _NEXTING_MAX_STEPS,
    per_horizon_rmse,
    per_horizon_running_rmse,
)

_CEILING_MESSAGE = "must fit the nexting protocol ceilings"


def test_rmse_at_protocol_ceiling_is_accepted() -> None:
    zeros = jnp.zeros((_NEXTING_MAX_STEPS, _NEXTING_MAX_HORIZONS), dtype=jnp.float32)
    result = per_horizon_rmse(zeros, zeros)
    assert result.shape == (_NEXTING_MAX_HORIZONS,)


def test_running_rmse_small_control_is_accepted() -> None:
    zeros = jnp.zeros((4, 2), dtype=jnp.float32)
    result = per_horizon_running_rmse(zeros, zeros, window_size=2)
    assert result.shape == (4, 2)


@pytest.mark.parametrize(
    "shape",
    [
        (_NEXTING_MAX_STEPS + 1, 1),
        (20_000, 1),
        (4, _NEXTING_MAX_HORIZONS + 1),
    ],
)
def test_rmse_above_protocol_ceiling_is_rejected(shape: tuple[int, int]) -> None:
    zeros = jnp.zeros(shape, dtype=jnp.float32)
    with pytest.raises(ValueError, match=_CEILING_MESSAGE):
        per_horizon_rmse(zeros, zeros)


def test_running_rmse_above_step_ceiling_is_rejected_before_window_scan() -> None:
    zeros = jnp.zeros((_NEXTING_MAX_STEPS + 1, 1), dtype=jnp.float32)
    with pytest.raises(ValueError, match=_CEILING_MESSAGE):
        per_horizon_running_rmse(zeros, zeros, window_size=_NEXTING_MAX_STEPS + 1)


def test_rmse_ceilings_cannot_be_bypassed_during_jit_tracing() -> None:
    oversized = jax.ShapeDtypeStruct((_NEXTING_MAX_STEPS + 1, 1), jnp.float32)
    with pytest.raises(ValueError, match=_CEILING_MESSAGE):
        jax.eval_shape(per_horizon_rmse, oversized, oversized)
