"""ObGD factored bounding must not flush a subnormal raw step to zero."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework import ObGD


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("observation", [1e-40, -1e-40])
def test_obgd_subnormal_raw_step_survives_factored_bound(
    observation: float, jit: bool
) -> None:
    # kappa is a float32 subnormal, so the update takes the factored
    # recovery path.  M = alpha * kappa * max(|error|, 1) * z_sum is
    # approximately 3 (the bias trace contributes z_sum ~= 1), hence
    # alpha_eff ~= 1e38 and the weight delta is alpha_eff * observation,
    # a normal float32 value, even though the raw step itself is subnormal.
    optimizer = ObGD(step_size=3e38, kappa=1e-38)
    update = jax.jit(optimizer.update) if jit else optimizer.update
    result = update(
        optimizer.init(1),
        jnp.float32(1.0),
        jnp.asarray([observation], dtype=jnp.float32),
    )

    alpha = float(np.float32(3e38))
    kappa = float(np.float32(1e-38))
    z_sum = abs(float(np.float32(observation))) + 1.0
    bound = alpha * kappa * z_sum
    expected_delta = (alpha / max(bound, 1.0)) * float(np.float32(observation))

    assert bool(result.update_applied)
    np.testing.assert_allclose(
        result.weight_delta, [expected_delta], rtol=1e-5, atol=0.0
    )
    assert float(result.weight_delta[0]) != 0.0
