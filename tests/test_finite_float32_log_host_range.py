"""Regression tests for finite_float32_log outside the float32 host range."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.core.types import create_tdidbd_state, finite_float32_log

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", [5e-46, 1e-50, 1e300])
def test_log_is_finite_when_host_value_narrows_to_zero_or_infinity(
    value: float,
) -> None:
    """A finite true log must not become -inf/inf through float32 narrowing."""
    result = finite_float32_log(value)
    assert bool(jnp.isfinite(result))
    assert float(result) == float(np.float32(math.log(value)))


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
