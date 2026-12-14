"""Out-of-range dream predictions must not ship as valid transitions.

dream_one_step gated finiteness, confidence, and model error, but a world
model predicting discount=2.0 produced a valid transition whose discount
amplifies the bootstrap in the GVF/SARSA converters, and a NaN (or >1)
behavior probability was copied into the transition unchecked.
"""

from typing import Any

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core.dreaming import (
    DreamBehaviorModelPrediction,
    DreamWorldModelPrediction,
    dream_one_step,
    init_dream_rollout_state,
)


class _World:
    def __init__(self, discount: float) -> None:
        self._discount = discount

    def predict(self, state: Any, observation: Any, action: Any, key: Any):
        del state, action, key
        return DreamWorldModelPrediction(
            next_observation=observation + 0.1,
            reward=jnp.array(1.0, dtype=jnp.float32),
            discount=jnp.array(self._discount, dtype=jnp.float32),
            terminated=jnp.array(False),
            confidence=jnp.array(1.0, dtype=jnp.float32),
            model_error=jnp.array(0.0, dtype=jnp.float32),
        )


class _Behavior:
    def __init__(self, probability: float) -> None:
        self._probability = probability

    def sample_action(self, state: Any, observation: Any, key: Any):
        del state, observation, key
        return DreamBehaviorModelPrediction(
            action=jnp.array(1, dtype=jnp.int32),
            action_probability=jnp.array(self._probability, dtype=jnp.float32),
            log_probability=jnp.array(0.0, dtype=jnp.float32),
        )


def _step(discount: float, probability: float):
    initial = init_dream_rollout_state(
        jnp.array([1.0, 2.0], dtype=jnp.float32), jr.key(0)
    )
    return dream_one_step(_World(discount), None, _Behavior(probability), None, initial)


def test_discount_above_one_is_invalid_and_stops_rollout() -> None:
    next_state, transition = _step(discount=2.0, probability=1.0)
    assert not bool(transition.valid)
    assert not bool(next_state.active)


@pytest.mark.parametrize("probability", [float("nan"), 1.5, -0.25])
def test_non_probability_behavior_probability_is_invalid(probability: float) -> None:
    next_state, transition = _step(discount=0.9, probability=probability)
    assert not bool(transition.valid)
    assert not bool(next_state.active)


def test_in_range_prediction_still_valid() -> None:
    next_state, transition = _step(discount=1.0, probability=0.5)
    assert bool(transition.valid)
    assert bool(next_state.active)
    assert float(transition.discount) == 1.0
    assert float(transition.behavior_probability) == 0.5
