"""Narrow-dtype utilities must not collapse the age-correction decay to 1."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.core.future_utility import bias_correct_future_utility

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_age_correction_keeps_decay_below_one_for_narrow_utilities(dtype) -> None:
    """decay=0.9999 rounds to exactly 1.0 in float16/bfloat16.

    Casting the decay to the utilities dtype before forming
    ``1 - decay**age`` therefore made the debias factor zero (the 1e-30
    floor also underflows to zero in float16) and the corrected utility
    infinite, even though the true corrected value (~9998) is
    representable in the narrow dtype.
    """
    utilities = jnp.array([1.0, 0.0], dtype=dtype)
    ages = jnp.array([1, 0], dtype=jnp.int32)

    corrected = bias_correct_future_utility(utilities, ages, 0.9999, "age")

    assert corrected.dtype == dtype
    assert np.isfinite(np.asarray(corrected, dtype=np.float32)).all()
    # Age-zero slots retain their raw value.
    assert float(corrected[1]) == 0.0
    # 1 / (1 - float32(0.9999)) ~= 9998.3, within narrow-dtype rounding.
    assert float(corrected[0]) == pytest.approx(9998.3, rel=0.02)


def test_age_correction_narrow_utilities_under_jit() -> None:
    utilities = jnp.array([2.0], dtype=jnp.float16)
    ages = jnp.array([2], dtype=jnp.int32)

    corrected = jax.jit(
        lambda values: bias_correct_future_utility(values, ages, 0.9999, "age")
    )(utilities)

    # 2 / (1 - 0.9999**2) ~= 10000.5
    assert float(corrected[0]) == pytest.approx(10000.5, rel=0.02)
