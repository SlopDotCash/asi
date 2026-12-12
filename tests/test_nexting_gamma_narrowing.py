"""Host discounts must not silently narrow to a float32 endpoint."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.utils.nexting import forward_view_returns, multi_horizon_returns


def test_gamma_below_one_narrowing_to_float32_one_is_rejected() -> None:
    cumulants = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)
    with pytest.raises(ValueError, match="gamma"):
        forward_view_returns(cumulants, gamma=1.0 - 1e-10)


def test_gamma_above_zero_narrowing_to_float32_zero_is_rejected() -> None:
    cumulants = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)
    with pytest.raises(ValueError, match="gamma"):
        forward_view_returns(cumulants, gamma=1e-50)


def test_gamma_vector_narrowing_to_endpoint_is_rejected() -> None:
    cumulants = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)
    gammas = np.array([0.5, 1.0 - 1e-10], dtype=np.float64)
    with pytest.raises(ValueError, match="gammas"):
        multi_horizon_returns(cumulants, gammas)


def test_exact_endpoints_and_representable_gamma_still_work() -> None:
    cumulants = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(forward_view_returns(cumulants, gamma=1.0)),
        np.array([3.0, 2.0, 1.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(forward_view_returns(cumulants, gamma=0.0)),
        np.array([1.0, 1.0, 1.0], dtype=np.float32),
    )
    near_one = float(np.nextafter(np.float32(1.0), np.float32(0.0)))
    long_cumulants = jnp.ones((100,), dtype=jnp.float32)
    result = forward_view_returns(long_cumulants, gamma=near_one)
    assert float(result[0]) < 100.0
