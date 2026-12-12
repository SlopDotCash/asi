"""Numeric-domain validation for the noise-curvature safe bound."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.benchmarks.noise_curvature_ipmnist import (
    noise_curvature_safe_bound,
)

_VALID = dict(
    mode="combined",
    batch_size=4,
    squared_gradient_mean=jnp.asarray(2.0),
    per_sample_gradient_variance=jnp.asarray(4.0),
    curvature_volatility=jnp.asarray(3.0),
    volatility_inflation=1.0,
    volatility_kappa=1.0,
    safety_factor=0.8,
)


@pytest.mark.parametrize(
    "override",
    [
        {"mode": "unknown"},
        {"mode": 1},
        {"batch_size": 0},
        {"batch_size": True},
        {"batch_size": 2**31},
        {"volatility_inflation": -0.1},
        {"volatility_inflation": 2.0},
        {"volatility_inflation": float("nan")},
        {"volatility_kappa": 0.0},
        {"volatility_kappa": -1.0},
        {"safety_factor": 0.0},
        {"safety_factor": -0.8},
        {"safety_factor": 2.0},
        {"safety_factor": float("inf")},
    ],
)
def test_safe_bound_rejects_out_of_domain_scalars(override) -> None:
    with pytest.raises(ValueError, match="must|outside"):
        noise_curvature_safe_bound(**{**_VALID, **override})


@pytest.mark.parametrize(
    "field",
    ["squared_gradient_mean", "per_sample_gradient_variance", "curvature_volatility"],
)
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_safe_bound_rejects_negative_or_nonfinite_statistics(field, value) -> None:
    with pytest.raises(ValueError, match="must"):
        noise_curvature_safe_bound(**{**_VALID, field: jnp.asarray(value)})


def test_safe_bound_valid_and_traced_nan() -> None:
    assert float(noise_curvature_safe_bound(**_VALID)) == pytest.approx(0.64)
    traced = jax.jit(
        lambda volatility: noise_curvature_safe_bound(
            **{**_VALID, "curvature_volatility": volatility}
        )
    )(jnp.asarray(-1.0))
    assert np.isnan(float(traced))
