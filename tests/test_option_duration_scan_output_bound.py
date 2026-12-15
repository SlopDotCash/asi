"""The scan-output preflight must charge the fixed-width per-step result."""

import jax.numpy as jnp

from alberta_framework.core.option_value_duration import (
    OptionValueDurationLearner,
    run_option_value_duration_from_arrays,
)


def test_large_option_count_scan_is_not_falsely_rejected():
    # 134 steps x (4 * 1_000_000 + 3) charged scalars overflowed the int32
    # byte bound, although the real result is 134 x 12 scalars.
    learner = OptionValueDurationLearner(1_000_000)
    state = learner.init(1)
    steps = 134
    result = run_option_value_duration_from_arrays(
        learner,
        state,
        jnp.zeros((steps, 1), dtype=jnp.float32),
        jnp.zeros((steps,), dtype=jnp.int32),
        jnp.zeros((steps,), dtype=jnp.float32),
        jnp.zeros((steps, 1), dtype=jnp.float32),
        jnp.zeros((steps,), dtype=jnp.float32),
    )
    assert result.predictions.shape == (steps, 2)
    assert result.updates_applied.shape == (steps,)
