"""Parent-selection masking must not let ineligible slots win at low temperature."""

import jax.numpy as jnp
import jax.random as jr

from alberta_framework.core.compositional_features import CompositionalFeatureLearner


def test_low_parent_temperature_still_excludes_ineligible_slots() -> None:
    learner = CompositionalFeatureLearner(
        n_features=4,
        n_tasks=1,
        parent_temperature=1.0e-9,
    )
    eligible = jnp.array([True, False, False, False])
    logits = learner._parent_logits(eligible, jnp.zeros(4, dtype=jnp.float32))

    assert int(jnp.argmax(logits)) == 0
    assert bool(jnp.all(jnp.isneginf(logits[1:])))
    for seed in range(8):
        assert int(jr.categorical(jr.key(seed), logits)) == 0


def test_parent_logits_keep_uniform_fallback_when_nothing_is_eligible() -> None:
    learner = CompositionalFeatureLearner(n_features=4, n_tasks=1)
    eligible = jnp.zeros(4, dtype=jnp.bool_)
    logits = learner._parent_logits(eligible, jnp.zeros(4, dtype=jnp.float32))

    assert bool(jnp.all(jnp.isfinite(logits)))
