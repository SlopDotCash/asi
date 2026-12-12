"""Hostile-input gates for the multi-head host helpers.

``multi_head_metrics_to_dicts`` dereferenced ``per_head_metrics`` off
any object and indexed columns 0..2 unconditionally, so a 2-column
array silently duplicated its last column into ``mean_step_size``
(JAX index clamping) and a 5-column array dropped the extras.
``multi_head_lifetime_counter_nbytes`` picked the byte count by
truthiness (``has_normalizer="yes"``/``[]``), and
``measure_multi_head_mlp_state_nbytes`` returned ``0`` for ``None`` and
counted arbitrary dicts of arrays as learner state.
"""

from types import SimpleNamespace

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core.multi_head_learner import (
    MultiHeadMLPLearner,
    measure_multi_head_mlp_state_nbytes,
    multi_head_lifetime_counter_nbytes,
    multi_head_metrics_to_dicts,
)


@pytest.fixture(scope="module")
def learner_and_state():
    learner = MultiHeadMLPLearner(n_heads=2, hidden_sizes=(4,), sparsity=0.0)
    return learner, learner.init(feature_dim=3, key=jr.key(0))


@pytest.fixture(scope="module")
def result(learner_and_state):
    learner, state = learner_and_state
    return learner.update(state, jnp.ones(3), jnp.array([1.0, 2.0]))


@pytest.mark.parametrize(
    "bad_result",
    [None, SimpleNamespace(per_head_metrics=jnp.ones((2, 3))), "x"],
)
def test_metrics_to_dicts_rejects_non_result(bad_result):
    with pytest.raises(ValueError, match="result"):
        multi_head_metrics_to_dicts(bad_result)


@pytest.mark.parametrize(
    "per_head_metrics",
    [
        jnp.ones((2, 2)),
        jnp.ones((2, 5)),
        jnp.ones((3,)),
        [[1.0, 2.0, 3.0]],
        jnp.ones((2, 3), dtype=jnp.bool_),
        None,
    ],
)
def test_metrics_to_dicts_rejects_hostile_per_head_metrics(result, per_head_metrics):
    mutated = result.replace(per_head_metrics=per_head_metrics)
    with pytest.raises(ValueError, match="per_head_metrics"):
        multi_head_metrics_to_dicts(mutated)


@pytest.mark.parametrize("has_normalizer", ["yes", 1, [], None])
def test_lifetime_counter_rejects_non_bool(has_normalizer):
    with pytest.raises(ValueError, match="has_normalizer"):
        multi_head_lifetime_counter_nbytes(has_normalizer=has_normalizer)


@pytest.mark.parametrize("state", [None, {"a": jnp.ones(3)}, "x", 5])
def test_measure_state_nbytes_rejects_non_state(state):
    with pytest.raises(ValueError, match="state"):
        measure_multi_head_mlp_state_nbytes(state)


def test_valid_helpers_unchanged(learner_and_state, result):
    _, state = learner_and_state
    dicts = multi_head_metrics_to_dicts(result)
    assert len(dicts) == 2
    assert all(d is not None and "squared_error" in d for d in dicts)
    assert multi_head_lifetime_counter_nbytes(has_normalizer=True) == 2 * (
        multi_head_lifetime_counter_nbytes(has_normalizer=False)
    )
    assert measure_multi_head_mlp_state_nbytes(state) > 0
