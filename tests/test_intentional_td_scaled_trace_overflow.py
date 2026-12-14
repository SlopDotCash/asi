"""A wide trace over the RMS divisor floor must keep its factored update."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.core.intentional_td import (
    IntentionalTDConfig,
    init_intentional_td,
    intentional_td_update,
)


@pytest.mark.parametrize("compiled", [False, True])
def test_wide_trace_over_rms_floor_keeps_representable_update(compiled):
    # beta2=0 with a zero gradient leaves the RMS divisor at its 1e-8 floor.
    # The decayed trace is 0.99e31, so trace / divisor = 9.9e38 overflows
    # float32, yet the normalized update is exactly representable:
    # eta / sqrt(sigma_corrected) * trace / (divisor * sqrt_norm_trace)
    #   = 0.5 / 1 * 9.9e30 / (1e-8 * 9.9e34) = 5000.
    weights = jnp.zeros(1, dtype=jnp.float32)
    config = IntentionalTDConfig(
        eta=0.5,
        gamma=0.99,
        lamda=1.0,
        beta2=0.0,
        use_rmsprop=True,
        use_adaptive_clip=False,
    )
    state = init_intentional_td(weights).replace(
        trace=jnp.array([1.0e31], dtype=jnp.float32),
        squared_gradient=jnp.zeros(1, dtype=jnp.float32),
        sigma=jnp.array(1.0 / 0.99, dtype=jnp.float32),
        step=jnp.array(9999, dtype=jnp.int32),
    )

    def update(w, optimizer_state):
        return intentional_td_update(
            w, optimizer_state, jnp.zeros_like(w), jnp.float32(1.0), config
        )

    changed, next_state = (jax.jit(update) if compiled else update)(weights, state)
    np.testing.assert_allclose(changed, [5000.0], rtol=1.0e-4, atol=0.0)
    assert all(np.all(np.isfinite(value)) for value in jax.tree.leaves(next_state))
