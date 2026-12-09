"""Masked family softmax must not zero out a very negative enabled family."""

import jax.numpy as jnp
import numpy as np

from alberta_framework.core.associative_memory import (
    AssociativeMemoryConfig,
    AssociativeMemoryLearner,
)


def test_enabled_family_below_mask_sentinel_keeps_its_probability() -> None:
    learner = AssociativeMemoryLearner(
        AssociativeMemoryConfig(
            vocab_size=3,
            block_size=2,
            suffix_length=2,
            max_features=4,
            feature_family="position_token",
            adaptive_feature_family=True,
        )
    )
    state = learner.init().replace(
        family_logits=jnp.array([-2.0e9, 0.0], dtype=jnp.float32)
    )
    prediction = learner.predict(
        state,
        jnp.array([1, 2], dtype=jnp.int32),
    )

    np.testing.assert_array_equal(
        np.asarray(prediction.family_probs),
        np.array([1.0, 0.0], dtype=np.float32),
    )
    assert float(prediction.scope_weights[0]) == 1.0
