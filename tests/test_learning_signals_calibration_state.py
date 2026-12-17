"""Unreachable calibration statistics must fail closed, not poison the detector.

``observe`` documents that a corrupt state fails closed: every availability
flag is zero and the state is returned unchanged.  The Welford calibration
fields have exact reachable-state invariants -- mean is zero before the
first calibration sample, M2 is zero before the second, and the sustained
change probability is only written after calibration completes -- but the
state check only range-checked those fields.  A state with a nonzero M2 at
calibration_count 0/1 was accepted, and because the first Welford update
sets the mean to the residual (delta / 1) while adding
``delta * (residual - new_mean) == 0`` to M2, the poisoned M2 survived
calibration intact and inflated the calibration scale permanently, so the
change detector could never fire.
"""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp

from alberta_framework.core.learning_signals import (
    LearningSignalEstimator,
    LearningSignalEstimatorConfig,
)


def _estimator() -> LearningSignalEstimator:
    return LearningSignalEstimator(
        LearningSignalEstimatorConfig(
            ensemble_size=2,
            target_dim=1,
            change_calibration_steps=4,
        )
    )


def _observe(estimator: LearningSignalEstimator, state):
    return estimator.observe(
        state,
        jnp.zeros((2, 1), dtype=jnp.float32),
        jnp.ones((2, 1), dtype=jnp.float32),
        jnp.ones((1,), dtype=jnp.float32),
        jnp.asarray(1.0, dtype=jnp.float32),
    )


def _assert_rejected_unchanged(estimator: LearningSignalEstimator, corrupt) -> None:
    next_state, signals = _observe(estimator, corrupt)
    assert not bool(signals.availability.input_valid)
    assert int(next_state.step_count) == int(corrupt.step_count)
    assert int(next_state.valid_count) == int(corrupt.valid_count)
    assert int(next_state.calibration_count) == int(corrupt.calibration_count)
    assert float(next_state.calibration_mean) == float(corrupt.calibration_mean)
    assert float(next_state.calibration_m2) == float(corrupt.calibration_m2)
    assert float(next_state.sustained_change_probability) == float(
        corrupt.sustained_change_probability
    )


def test_nonzero_calibration_mean_before_any_sample_is_corrupt() -> None:
    estimator = _estimator()
    corrupt = replace(
        estimator.init(),
        calibration_mean=jnp.asarray(0.5, dtype=jnp.float32),
    )
    _assert_rejected_unchanged(estimator, corrupt)


def test_nonzero_calibration_m2_before_second_sample_is_corrupt() -> None:
    estimator = _estimator()
    for count in (0, 1):
        corrupt = replace(
            estimator.init(),
            step_count=jnp.asarray(count, dtype=jnp.int32),
            valid_count=jnp.asarray(count, dtype=jnp.int32),
            calibration_count=jnp.asarray(count, dtype=jnp.int32),
            calibration_mean=jnp.asarray(1.0 if count else 0.0, dtype=jnp.float32),
            calibration_m2=jnp.asarray(10.0, dtype=jnp.float32),
        )
        _assert_rejected_unchanged(estimator, corrupt)


def test_sustained_change_probability_before_calibration_is_corrupt() -> None:
    estimator = _estimator()
    corrupt = replace(
        estimator.init(),
        step_count=jnp.asarray(2, dtype=jnp.int32),
        valid_count=jnp.asarray(2, dtype=jnp.int32),
        calibration_count=jnp.asarray(2, dtype=jnp.int32),
        calibration_mean=jnp.asarray(1.0, dtype=jnp.float32),
        sustained_change_probability=jnp.asarray(0.9, dtype=jnp.float32),
    )
    _assert_rejected_unchanged(estimator, corrupt)


def test_reachable_calibration_states_still_observe() -> None:
    estimator = _estimator()
    state = estimator.init()
    for _ in range(4):
        state, signals = _observe(estimator, state)
        assert bool(signals.availability.input_valid)
    assert int(state.calibration_count) == 4
    state, signals = _observe(estimator, state)
    assert bool(signals.availability.input_valid)
    assert bool(signals.availability.change_probability)
