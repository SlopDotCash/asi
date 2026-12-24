"""Stratum variance must not overflow before the averaging step."""

import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.core.delight import (
    discrete_delightful_policy_gradient,
    stratify_delight_outcomes,
)

pytestmark = pytest.mark.unit


def _result(advantages: np.ndarray):
    return discrete_delightful_policy_gradient(
        jnp.full(advantages.shape, -1.0, dtype=jnp.float32),
        jnp.asarray(advantages, dtype=jnp.float32),
    )


def test_common_variance_survives_one_large_advantage_among_many() -> None:
    """Squaring deviations first overflows even when the variance fits.

    One advantage of 1e20 among 999 zeros has population variance
    ~9.99e36, representable in float32, but the squared deviation
    (~1e40) is not, so the reported variance was inf.
    """
    advantages = np.zeros(1000, dtype=np.float32)
    advantages[0] = 1e20
    result = _result(advantages)

    out = stratify_delight_outcomes(result, jnp.zeros(1000, dtype=jnp.bool_))

    expected = float(np.var(advantages.astype(np.float64)))
    assert np.isfinite(float(out.common_advantage_variance))
    assert float(out.common_advantage_variance) == pytest.approx(expected, rel=1e-5)
    # The empty rare stratum keeps its zero variance.
    assert float(out.rare_advantage_variance) == 0.0


def test_rare_variance_survives_opposite_large_advantages() -> None:
    advantages = np.zeros(1000, dtype=np.float32)
    advantages[0] = 1e20
    advantages[1] = -1e20
    rare_mask = np.zeros(1000, dtype=bool)
    rare_mask[:2] = True
    result = _result(advantages)

    out = stratify_delight_outcomes(result, jnp.asarray(rare_mask))

    # Rare stratum is {1e20, -1e20}: variance 1e40 is not representable in
    # float32, so inf is the honest result there; the common stratum of
    # zeros stays exactly zero.
    assert float(out.rare_advantage_variance) == np.inf
    assert float(out.common_advantage_variance) == 0.0
