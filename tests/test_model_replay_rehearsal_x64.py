"""Regression tests: model-replay rehearsal resource accounting under JAX x64 mode.

``ModelReplayRehearsal`` records its persistent byte budget from the fresh
template state with ``_logical_tree_size``, which resolved every leaf through
``jnp.asarray``.  Python scalars (and weakly typed leaves materialized across a
``jax.jit`` boundary) therefore counted as 8-byte float64/int64 values under
``JAX_ENABLE_X64=1`` while the ``WorldModelEnsemble`` child reported the same
member clocks as 4-byte canonical scalars, so constructing the composer raised
``RuntimeError: composer resource accounting disagrees with allocated state``
and ``resource_budget`` reported a x64-dependent ``composer_state_bytes``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from jax import Array

from alberta_framework.core.dual_replay import DualReplayConfig
from alberta_framework.core.learning_signals import LearningSignalEstimatorConfig
from alberta_framework.core.model_replay_rehearsal import (
    ModelReplayRehearsal,
    ModelReplayRehearsalConfig,
    RealModelReplayEvent,
    _logical_tree_size,
)
from alberta_framework.core.world_model import ActionConditionedWorldModelConfig
from alberta_framework.core.world_model_ensemble import WorldModelEnsembleConfig

pytestmark = pytest.mark.unit

_OBSERVATION_DIM = 2
_N_ACTIONS = 3


def _config(*, action_dim: int = 1) -> ModelReplayRehearsalConfig:
    target_dim = _OBSERVATION_DIM + 2
    model = ActionConditionedWorldModelConfig(
        observation_dim=_OBSERVATION_DIM,
        n_actions=_N_ACTIONS,
        hidden_sizes=(),
        gamma=0.95,
        step_size=0.05,
        sparsity=0.0,
        use_layer_norm=False,
        error_decay=0.8,
    )
    signals = LearningSignalEstimatorConfig(
        ensemble_size=2,
        target_dim=target_dim,
        progress_warmup_steps=2,
        change_calibration_steps=2,
        fast_loss_decay=0.5,
        slow_loss_decay=0.9,
        max_input_magnitude=100.0,
        max_predicted_variance=10_000.0,
    )
    ensemble = WorldModelEnsembleConfig(
        model=model,
        signal_estimator=signals,
        ensemble_size=2,
        bootstrap_probability=0.5,
        residual_variance_decay=0.8,
        residual_variance_warmup_steps=1,
        residual_variance_floor=1e-6,
    )
    replay = DualReplayConfig(
        total_capacity=8,
        short_term_capacity=4,
        observation_dim=_OBSERVATION_DIM,
        action_dim=action_dim,
        short_term_sample_size=2,
        long_term_sample_size=2,
    )
    return ModelReplayRehearsalConfig(
        ensemble=ensemble,
        replay=replay,
        action_encoding="scalar_index",
    )


def _event(*, action: int, observation: Array, next_observation: Array) -> RealModelReplayEvent:
    return RealModelReplayEvent(  # type: ignore[call-arg]
        observation=observation,
        action=jnp.asarray(action, dtype=jnp.int32),
        reward=jnp.asarray(0.5, dtype=jnp.float32),
        discount=jnp.asarray(0.99, dtype=jnp.float32),
        terminated=jnp.asarray(False),
        truncated=jnp.asarray(False),
        next_observation=next_observation,
        representation_version=jnp.asarray(0, dtype=jnp.int32),
        provenance_id=jnp.asarray(0, dtype=jnp.int32),
        source_id=jnp.asarray(0, dtype=jnp.int32),
        safety_cost=jnp.asarray(0.0, dtype=jnp.float32),
        safety_cost_available=jnp.asarray(True),
        valid=jnp.asarray(True),
    )


def _mixed_tree() -> dict[str, object]:
    return {
        "python_float": 1.5,
        "python_int": 3,
        "python_bool": True,
        "float32": jnp.zeros((3,), dtype=jnp.float32),
        "int32": jnp.zeros((2,), dtype=jnp.int32),
        "key": jr.key(0),
    }


def test_logical_tree_size_is_x64_invariant() -> None:
    expected = _logical_tree_size(_mixed_tree())
    with jax.enable_x64(True):
        observed = _logical_tree_size(_mixed_tree())

    assert observed == expected
    scalars, nbytes = expected
    # key data counts as two uint32 words and a bool occupies one byte.
    assert scalars == 1 + 1 + 1 + 3 + 2 + 2
    assert nbytes == 4 + 4 + 1 + 12 + 8 + 8


def test_construction_and_resource_budget_are_x64_invariant() -> None:
    expected = ModelReplayRehearsal(_config()).resource_budget().to_config()
    with jax.enable_x64(True):
        rehearsal = ModelReplayRehearsal(_config())
        observed = rehearsal.resource_budget().to_config()
        state = rehearsal.init(jr.key(0))

    assert observed == expected
    assert int(state.persistent_bytes) == expected["persistent_state_bytes"]
    assert _logical_tree_size(state.ensemble_state)[1] == expected["ensemble_state_bytes"]
    assert _logical_tree_size(state.replay_state)[1] == expected["replay_state_bytes"]


def test_real_rehearsal_transaction_runs_with_x64_enabled() -> None:
    rehearsal = ModelReplayRehearsal(_config())
    budget = rehearsal.resource_budget()
    with jax.enable_x64(True):
        state = rehearsal.init(jr.key(0))
        key = jr.key(7)
        for action in range(_N_ACTIONS):
            key, subkey = jr.split(key)
            obs_key, next_key = jr.split(subkey)
            event = _event(
                action=action,
                observation=jr.normal(obs_key, (_OBSERVATION_DIM,), dtype=jnp.float32),
                next_observation=jr.normal(next_key, (_OBSERVATION_DIM,), dtype=jnp.float32),
            )
            result = rehearsal.step(state, event)
            state = result.state

            assert bool(result.diagnostics.transaction_applied)
            assert bool(jnp.any(result.trace.model_updates_applied))
            assert int(state.accepted_real_event_count) == action + 1
            assert int(state.rehearsal_applied_count) > 0

        scalars, nbytes = _logical_tree_size(state)

    assert (scalars, nbytes) == (budget.persistent_state_scalars, budget.persistent_state_bytes)
    assert int(state.persistent_bytes) == budget.persistent_state_bytes
    assert _logical_tree_size(state.ensemble_state)[1] == budget.ensemble_state_bytes
