"""Regression test: update entropy must not use the likelihood floor.

``BehaviorModelConfig.min_probability`` is a floor for likelihood and
importance-ratio helpers and may legally approach 1.  Flooring the entropy
log argument at that value reported near-zero entropy for a uniform
predictive distribution; entropy must describe the distribution itself.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

from alberta_framework.core.behavior_model import (
    BehaviorModel,
    BehaviorModelConfig,
)


@pytest.mark.parametrize("min_probability", [1e-6, 0.01, 0.4, 0.9])
def test_update_entropy_is_distribution_entropy_not_likelihood_floor(
    min_probability: float,
) -> None:
    # Zero-initialized weights give a uniform distribution over 2 actions,
    # whose entropy is exactly log(2) regardless of the likelihood floor.
    model = BehaviorModel(
        BehaviorModelConfig(n_actions=2, min_probability=min_probability)
    )
    state = model.init(feature_dim=2, key=jax.random.key(0))
    result = model.update(
        state,
        jnp.ones(2, dtype=jnp.float32),
        jnp.array(0, dtype=jnp.int32),
    )
    assert bool(result.update_applied)
    assert float(result.entropy) == pytest.approx(math.log(2.0), abs=1e-6)
