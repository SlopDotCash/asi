from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.benchmarks.adalin import (
    AdaLinConfig,
    adalin_sgd_step_transaction,
    initialize_adalin_state,
)


@pytest.mark.parametrize(
    "learning_rate",
    [
        5e-324,  # smallest positive binary64; narrows to float32 zero
        1e-40,  # float32 subnormal
        1e308,  # narrows to float32 infinity
    ],
)
def test_config_refuses_learning_rate_outside_normal_float32_range(
    learning_rate: float,
) -> None:
    with pytest.raises(ValueError, match="normal float32 range"):
        AdaLinConfig(learning_rate=learning_rate)


def test_config_accepts_normal_float32_learning_rates() -> None:
    tiny = float(np.finfo(np.float32).tiny)
    assert AdaLinConfig(learning_rate=tiny).learning_rate == tiny
    assert AdaLinConfig(learning_rate=0.01).learning_rate == 0.01


def test_sgd_step_refuses_learning_rate_that_narrows_to_float32_zero() -> None:
    config = AdaLinConfig(
        tasks=2, examples_per_task=4, batch_size=2, hidden_widths=(3, 2), classes=2
    )
    state = initialize_adalin_state(config, input_dim=4, classes=2, seed=7)
    with pytest.raises(ValueError, match="normal float32 range"):
        adalin_sgd_step_transaction(
            state,
            jnp.ones((2, 4), dtype=jnp.float32),
            jnp.array([0, 1], dtype=jnp.int32),
            learning_rate=5e-324,
            mechanism_enabled=True,
        )
