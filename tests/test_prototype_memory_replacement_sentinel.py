"""Regression: replacement must recycle the least-used slot even when its
``last_update`` has saturated at int32 max.

``_replacement_slot`` masked non-least-used slots with an int32-max
sentinel. A least-used slot whose ``last_update`` is itself int32 max
(reachable once ``step_count`` saturates, and valid per
``_state_is_valid``) tied with that sentinel, so ``argmin`` could return
an earlier, more-used slot and discard its prototype instead.
"""

import jax.numpy as jnp
import numpy as np

from alberta_framework.core.prototype_memory import (
    PrototypeMemoryConfig,
    PrototypeMemoryLearner,
    PrototypeMemoryState,
)

_INT32_MAX = 2**31 - 1


def _learner() -> PrototypeMemoryLearner:
    return PrototypeMemoryLearner(
        PrototypeMemoryConfig(feature_dim=2, n_classes=2, slots_per_class=2)
    )


def _state(
    counts: list[int], last_update: list[int], step_count: int
) -> PrototypeMemoryState:
    return PrototypeMemoryState(
        means=jnp.asarray(
            [[[0.0, 0.0], [10.0, 10.0]], [[0.0, 0.0], [0.0, 0.0]]],
            dtype=jnp.float32,
        ),
        counts=jnp.asarray([counts, [0, 0]], dtype=jnp.int32),
        last_update=jnp.asarray([last_update, [0, 0]], dtype=jnp.int32),
        step_count=jnp.asarray(step_count, dtype=jnp.int32),
    )


def _novel_update(state: PrototypeMemoryState) -> PrototypeMemoryState:
    result = _learner().update(
        state,
        jnp.asarray([20.0, 20.0], dtype=jnp.float32),
        jnp.asarray([1.0, 0.0], dtype=jnp.float32),
    )
    assert bool(result.update_applied)
    return result.state


def test_saturated_least_used_slot_is_recycled_not_more_used_slot() -> None:
    state = _novel_update(_state([5, 1], [0, _INT32_MAX], _INT32_MAX))
    # Slot 1 (count 1) is recycled; slot 0 (count 5) keeps its prototype.
    np.testing.assert_array_equal(np.asarray(state.counts[0]), [5, 1])
    np.testing.assert_array_equal(
        np.asarray(state.means[0, 0]), np.asarray([0.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        np.asarray(state.means[0, 1]), np.asarray([20.0, 20.0], dtype=np.float32)
    )


def test_least_used_slot_is_recycled_before_saturation() -> None:
    state = _novel_update(_state([5, 1], [0, 7], 7))
    np.testing.assert_array_equal(np.asarray(state.counts[0]), [5, 1])
    np.testing.assert_array_equal(
        np.asarray(state.means[0, 1]), np.asarray([20.0, 20.0], dtype=np.float32)
    )


def test_oldest_slot_wins_among_least_used_ties() -> None:
    state = _novel_update(_state([1, 1], [3, 7], 7))
    np.testing.assert_array_equal(
        np.asarray(state.means[0, 0]), np.asarray([20.0, 20.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        np.asarray(state.means[0, 1]), np.asarray([10.0, 10.0], dtype=np.float32)
    )
