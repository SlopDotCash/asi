"""Hostile learner identity for the Gradient-TD learning-loop runner."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.core import off_policy_td as optd

OBS = jnp.zeros((2, 3), dtype=jnp.float32)
SCALARS = jnp.zeros((2,), dtype=jnp.float32)


@pytest.mark.parametrize("hostile", [None, 5, "learner", {}, []])
def test_loop_rejects_hostile_learner_identity(hostile) -> None:
    learner = optd.GradientTDLinearLearner()
    with pytest.raises(TypeError, match=r"learner must be an exact GradientTDLinearLearner"):
        optd.run_gradient_td_learning_loop(
            hostile, learner.init(3), OBS, SCALARS, OBS, SCALARS, SCALARS
        )


def test_valid_loop_still_runs() -> None:
    learner = optd.GradientTDLinearLearner()
    result = optd.run_gradient_td_learning_loop(
        learner, learner.init(3), OBS, SCALARS, OBS, SCALARS, SCALARS
    )
    assert result.predictions.shape == (2,)
