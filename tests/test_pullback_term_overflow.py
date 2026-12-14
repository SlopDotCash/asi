import jax.numpy as jnp
import numpy as np

import alberta_framework.core.prototype_feature_lifecycle as lifecycle_module


def _sum(pair_gradient, live=(True, True)):
    return lifecycle_module._scale_safe_pair_gradient_sum(
        jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float32),
        jnp.asarray([0, 0], dtype=jnp.int32),
        jnp.asarray(pair_gradient, dtype=jnp.float32),
        jnp.asarray([2.0, 2.0], dtype=jnp.float32),
        jnp.asarray([1, 2], dtype=jnp.int32),
        jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        jnp.asarray(live, dtype=jnp.bool_),
    )


def test_cancelling_terms_that_overflow_float32_still_sum() -> None:
    # Each term is +/-6e38, which overflows float32 on its own; the exact
    # pullback is 1 + 6e38 - 6e38 = 1 on the first coordinate.
    result = _sum([3.0e38, -3.0e38])
    np.testing.assert_array_equal(
        result,
        np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
    )


def test_unrepresentable_sum_still_overflows() -> None:
    result = _sum([3.0e38, 3.0e38])
    assert not bool(jnp.isfinite(result[0]))


def test_inactive_terms_contribute_nothing() -> None:
    result = _sum([3.0e38, -3.0e38], live=(False, False))
    np.testing.assert_array_equal(
        result,
        np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
    )
