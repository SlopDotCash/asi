"""Regression tests for finite_float32_log outside the float32 host range."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.core.types import create_tdidbd_state, finite_float32_log

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", [5e-46, 1e-50])
def test_log_is_finite_when_host_value_narrows_to_zero(
    value: float,
) -> None:
    """A finite true log must not become -inf through float32 narrowing."""
    result = finite_float32_log(value)
    assert bool(jnp.isfinite(result))
    assert float(result) == float(np.float32(math.log(value)))


def test_log_of_a_value_narrowing_to_infinity_is_the_float32_log() -> None:
    """1e300 narrows to float32 inf, but its true log (~690.8) fits
    float32 easily, so the host-value log is the finite correct result.
    (~88.7 is log(float32_max), where exp overflows, not a log bound.)"""
    result = finite_float32_log(1e300)
    assert float(result) == float(np.float32(math.log(1e300)))
    assert bool(jnp.isfinite(result))


def test_state_factory_keeps_finite_log_below_float32_subnormal_range() -> None:
    state = create_tdidbd_state(2, initial_step_size=1e-50)
    expected = np.float32(math.log(1e-50))
    np.testing.assert_array_equal(state.log_step_sizes, np.full(2, expected))
    np.testing.assert_array_equal(state.bias_log_step_size, expected)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.0, -math.inf), (math.inf, math.inf)],
)
def test_log_preserves_nonfinite_endpoints(value: float, expected: float) -> None:
    assert float(finite_float32_log(value)) == expected
