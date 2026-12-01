"""Regression tests: world-model ensemble resource accounting under JAX x64 mode.

``WorldModelEnsemble.resource_budget`` counts the logical member state with
``_logical_tree_accounting`` and ``WorldModelEnsembleResourceBudget`` requires
every member scalar to occupy four bytes. The learner lifecycle carries Python
``float`` fields (``birth_timestamp``, ``uptime_s``) and ``jnp.asarray`` resolves
Python scalars against the global x64 flag, so the same fresh state accounted
as two float64 scalars per member under ``JAX_ENABLE_X64=1`` and the public
``resource_budget`` raised ``ValueError: member_state_bytes_per_member does not
match the world-model ensemble implementation``. The member static signature
resolved the same scalars against the flag that was active when the ensemble
was constructed, so an ensemble built under x32 rejected a state produced under
``jax.enable_x64(True)``. After ``update``/``replay_update``, ``lax.cond`` and
the jitted member update materialized the host-only clocks as float64 under
x64, so the committed state no longer matched the recorded budget either.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.core.learning_signals import LearningSignalEstimatorConfig
from alberta_framework.core.world_model import ActionConditionedWorldModelConfig
from alberta_framework.core.world_model_ensemble import (
    WorldModelEnsemble,
    WorldModelEnsembleConfig,
    WorldModelEnsembleResourceBudget,
    _logical_leaf_array,
    _logical_tree_accounting,
    _tree_static_signature,
)

pytestmark = pytest.mark.unit


def _config() -> WorldModelEnsembleConfig:
    model = ActionConditionedWorldModelConfig(
        observation_dim=2,
        n_actions=2,
        gamma=0.95,
        hidden_sizes=(),
        step_size=0.05,
        sparsity=0.0,
        use_layer_norm=False,
        error_decay=0.8,
    )
    signals = LearningSignalEstimatorConfig(
        ensemble_size=2,
        target_dim=4,
        progress_warmup_steps=2,
        change_calibration_steps=2,
        fast_loss_decay=0.5,
        slow_loss_decay=0.9,
        max_input_magnitude=100.0,
        max_predicted_variance=10_000.0,
        max_observed_loss=10_000.0,
    )
    return WorldModelEnsembleConfig(
        model=model,
        signal_estimator=signals,
        ensemble_size=2,
        bootstrap_probability=0.5,
        residual_variance_decay=0.8,
        residual_variance_warmup_steps=1,
        residual_variance_floor=1.0e-6,
    )


def _event() -> tuple[jax.Array, ...]:
    observation = jnp.asarray([0.1, -0.2], dtype=jnp.float32)
    action = jnp.asarray(0, dtype=jnp.int32)
    reward = jnp.asarray(0.3, dtype=jnp.float32)
    discount = jnp.asarray(0.9, dtype=jnp.float32)
    next_observation = observation + jnp.asarray([0.05, -0.03], dtype=jnp.float32)
    return observation, action, reward, discount, next_observation


def _invalid_event() -> tuple[jax.Array, ...]:
    observation, action, _reward, discount, next_observation = _event()
    return observation, action, jnp.asarray(jnp.nan, dtype=jnp.float32), discount, next_observation


def _mixed_tree() -> dict[str, object]:
    return {
        "python_float": 0.0,
        "python_int": 3,
        "python_bool": True,
        "float32": jnp.ones((2,), dtype=jnp.float32),
        "int32": jnp.zeros((3,), dtype=jnp.int32),
        "key": jr.key(0),
    }


def test_logical_tree_accounting_is_x64_invariant() -> None:
    accounting32 = _logical_tree_accounting(_mixed_tree())
    expected = {
        "float32_scalars": 3,
        "float64_scalars": 0,
        "int32_scalars": 4,
        "int64_scalars": 0,
        "uint32_scalars": 2,
        "bool_scalars": 1,
    }
    assert dataclasses.asdict(accounting32) == expected
    with jax.enable_x64(True):
        accounting64 = _logical_tree_accounting(_mixed_tree())
        # A jit boundary materializes the Python scalars as weakly typed
        # float64/int64/bool leaves under x64; they are still 4-byte scalars.
        materialized = _logical_tree_accounting(jax.jit(lambda tree: tree)(_mixed_tree()))
        explicit = _logical_tree_accounting({"f64": jnp.asarray(1.5, dtype=jnp.float64)})
    assert dataclasses.asdict(accounting64) == expected
    assert dataclasses.asdict(materialized) == expected
    assert dataclasses.asdict(explicit)["float64_scalars"] == 1
    assert dataclasses.asdict(explicit)["float32_scalars"] == 0


def test_member_state_accounting_is_x64_invariant() -> None:
    ensemble = WorldModelEnsemble(_config())
    state32 = ensemble.init(jr.key(7))
    with jax.enable_x64(True):
        state64 = ensemble.init(jr.key(7))
    accounting32 = _logical_tree_accounting(state32.member_states[0])
    accounting64 = _logical_tree_accounting(state64.member_states[0])
    assert accounting32.float64_scalars == 0
    assert accounting64.int64_scalars == 0
    assert dataclasses.asdict(accounting64) == dataclasses.asdict(accounting32)


def test_resource_budget_is_x64_invariant() -> None:
    ensemble = WorldModelEnsemble(_config())
    budget32 = ensemble.resource_budget(ensemble.init(jr.key(0)))
    assert isinstance(budget32, WorldModelEnsembleResourceBudget)
    assert budget32.member_state_bytes_per_member == 4 * budget32.member_state_scalars_per_member
    with jax.enable_x64(True):
        budget64 = ensemble.resource_budget(ensemble.init(jr.key(0)))
    assert budget64.to_config() == budget32.to_config()


def test_update_and_budget_run_with_x64_enabled() -> None:
    ensemble = WorldModelEnsemble(_config())
    reference = ensemble.resource_budget(ensemble.init(jr.key(71))).to_config()
    with jax.enable_x64(True):
        result = ensemble.update(ensemble.init(jr.key(71)), *_event())
        budget = ensemble.resource_budget(result.state)
        replay = ensemble.replay_update(result.state, *_event(), jnp.asarray(True))
        replay_budget = ensemble.resource_budget(replay.state)
        # A state committed under x64 must still satisfy the static contract the
        # ensemble recorded under x32, so a second event is accepted as well.
        second = ensemble.update(result.state, *_event())
        second_budget = ensemble.resource_budget(second.state)
    assert bool(result.diagnostics.applied)
    assert bool(replay.diagnostics.applied)
    assert bool(second.diagnostics.applied)
    assert budget.to_config() == reference
    assert replay_budget.to_config() == reference
    assert second_budget.to_config() == reference


def test_committed_member_host_clocks_stay_canonical_scalars_under_x64() -> None:
    ensemble = WorldModelEnsemble(_config())
    with jax.enable_x64(True):
        state = ensemble.init(jr.key(71))
        updated = ensemble.update(state, *_event()).state
        replayed = ensemble.replay_update(state, *_event(), jnp.asarray(True)).state
        rejected = ensemble.update(state, *_invalid_event()).state
        rejected_replay = ensemble.replay_update(state, *_invalid_event(), jnp.asarray(True))
        rejected_budget = ensemble.resource_budget(rejected).to_config()
        rejected_replay_budget = ensemble.resource_budget(rejected_replay.state).to_config()
        committed_budget = ensemble.resource_budget(updated).to_config()
    reference = ensemble.resource_budget(ensemble.init(jr.key(71))).to_config()
    assert rejected_budget == reference
    assert rejected_replay_budget == reference
    assert committed_budget == reference
    # The ensemble never commits a strongly typed clock: a Python float or a weakly
    # typed scalar is counted as one float32 word under either flag, and its value
    # is never quantized.
    for committed in (updated, replayed, rejected, rejected_replay.state):
        for member in committed.member_states:
            for name in ("birth_timestamp", "uptime_s"):
                clock = getattr(member.learner_state, name)
                assert isinstance(clock, float) or getattr(clock, "weak_type", False)
                logical = _logical_leaf_array(clock)
                assert logical.shape == ()
                assert logical.dtype == jnp.float32
    for before, after in zip(state.member_states, updated.member_states, strict=True):
        assert float(after.learner_state.birth_timestamp) == float(
            before.learner_state.birth_timestamp
        )


def test_member_static_signature_is_x64_invariant() -> None:
    signature32 = _tree_static_signature(_mixed_tree())
    with jax.enable_x64(True):
        signature64 = _tree_static_signature(_mixed_tree())
        materialized64 = _tree_static_signature(jax.jit(lambda tree: tree)(_mixed_tree()))
    assert signature64 == signature32
    assert materialized64 == signature32
