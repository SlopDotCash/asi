# mypy: disable-error-code="call-arg"
"""Unit contracts for the bounded recurrent latent world-model ensemble."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from alberta_framework.core.recurrent_latent_world_model_ensemble import (
    EVIDENCE_LEVEL,
    SCIENTIFIC_PROMOTION_ALLOWED,
    RecurrentLatentDecisionCache,
    RecurrentLatentTransitionRecord,
    RecurrentLatentWorldModelEnsemble,
    RecurrentLatentWorldModelEnsembleConfig,
    RecurrentLatentWorldModelEnsembleState,
    _scale_safe_mean,
    _scale_safe_mean_and_variance,
    _tree_l2_norm,
    load_recurrent_latent_world_model_ensemble_checkpoint,
    save_recurrent_latent_world_model_ensemble_checkpoint,
)

pytestmark = pytest.mark.unit

OBSERVATION = jnp.asarray((0.25, -0.5), dtype=jnp.float32)
ACTION = jnp.asarray(1, dtype=jnp.int32)
BOOTSTRAP = jnp.asarray((0.75, 0.125), dtype=jnp.float32)


def _config(**overrides: Any) -> RecurrentLatentWorldModelEnsembleConfig:
    values: dict[str, Any] = {
        "observation_dim": 2,
        "n_actions": 2,
        "latent_dim": 3,
        "ensemble_size": 3,
        "learning_rate": 0.01,
        "bootstrap_probability": 0.8,
        "uncertainty_warmup_steps": 1,
        "max_updates": 8,
    }
    values.update(overrides)
    return RecurrentLatentWorldModelEnsembleConfig(**values)


def _transition(
    *,
    observation: jax.Array = OBSERVATION,
    action: jax.Array = ACTION,
    reward: float = 0.5,
    discount: float = 0.9,
    terminated: bool = False,
    truncated: bool = False,
    bootstrap_observation: jax.Array = BOOTSTRAP,
    next_decision_observation: jax.Array = BOOTSTRAP,
) -> RecurrentLatentTransitionRecord:
    return RecurrentLatentTransitionRecord(
        observation=observation,
        action=action,
        reward=jnp.asarray(reward, dtype=jnp.float32),
        discount=jnp.asarray(discount, dtype=jnp.float32),
        terminated=jnp.asarray(terminated, dtype=jnp.bool_),
        truncated=jnp.asarray(truncated, dtype=jnp.bool_),
        bootstrap_observation=bootstrap_observation,
        next_decision_observation=next_decision_observation,
    )


def _decision(
    model: RecurrentLatentWorldModelEnsemble,
    state: RecurrentLatentWorldModelEnsembleState,
    observation: jax.Array = OBSERVATION,
    action: jax.Array = ACTION,
) -> RecurrentLatentDecisionCache:
    return cast(
        RecurrentLatentDecisionCache,
        model.decide(state, model.start(state, observation), action),
    )


def _assert_tree_equal(left: Any, right: Any) -> None:
    left_leaves, left_tree = jax.tree_util.tree_flatten(left)
    right_leaves, right_tree = jax.tree_util.tree_flatten(right)
    assert cast(Any, left_tree) == right_tree
    assert len(left_leaves) == len(right_leaves)
    for left_leaf, right_leaf in zip(left_leaves, right_leaves, strict=True):
        if jnp.issubdtype(left_leaf.dtype, jax.dtypes.prng_key):
            np.testing.assert_array_equal(jr.key_data(left_leaf), jr.key_data(right_leaf))
        else:
            np.testing.assert_array_equal(left_leaf, right_leaf)


def _assert_tree_close(left: Any, right: Any) -> None:
    left_leaves, left_tree = jax.tree_util.tree_flatten(left)
    right_leaves, right_tree = jax.tree_util.tree_flatten(right)
    assert cast(Any, left_tree) == right_tree
    for left_leaf, right_leaf in zip(left_leaves, right_leaves, strict=True):
        if jnp.issubdtype(left_leaf.dtype, jax.dtypes.prng_key):
            np.testing.assert_array_equal(jr.key_data(left_leaf), jr.key_data(right_leaf))
        else:
            np.testing.assert_allclose(left_leaf, right_leaf, rtol=1.0e-6, atol=1.0e-6)


def test_config_roundtrip_is_strict_bounded_and_development_only() -> None:
    config = _config()
    restored = RecurrentLatentWorldModelEnsembleConfig.from_config(config.to_config())
    assert restored == config
    assert EVIDENCE_LEVEL == "L0"
    assert SCIENTIFIC_PROMOTION_ALLOWED is False
    assert config.target_dim == 4
    assert config.raw_output_dim == 8

    malformed = dict(config.to_config())
    malformed["task_id"] = 7
    with pytest.raises(ValueError, match="fields"):
        RecurrentLatentWorldModelEnsembleConfig.from_config(malformed)
    malformed = dict(config.to_config())
    malformed["learning_rate"] = "0.01"
    with pytest.raises(ValueError, match="real non-boolean"):
        RecurrentLatentWorldModelEnsembleConfig.from_config(malformed)
    with pytest.raises(ValueError, match="at least 2"):
        _config(ensemble_size=1)
    with pytest.raises(ValueError, match="warmup"):
        _config(uncertainty_warmup_steps=9)
    with pytest.raises(ValueError, match="variance_floor"):
        _config(variance_floor=2.0, max_variance=1.0)
    with pytest.raises(ValueError, match="bootstrap_probability"):
        _config(bootstrap_probability=1.0)


def test_initialization_is_distinct_fixed_width_and_exactly_accounted() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(0))
    assert bool(model.state_valid(state))
    assert not np.array_equal(
        state.member_parameters[0].mean_kernel,
        state.member_parameters[1].mean_kernel,
    )
    budget = model.resource_budget(state)
    assert budget.trainable_scalars_per_member == model.config.trainable_scalars_per_member
    assert budget.total_trainable_scalars == (
        model.config.ensemble_size * model.config.trainable_scalars_per_member
    )
    assert budget.persistent_state_bytes == model.config.state_nbytes
    assert budget.bootstrap_prng_keys == 1
    assert budget.bootstrap_prng_uint32_scalars == 2
    assert budget.member_gradient_candidates_per_event == model.config.ensemble_size
    assert budget.max_member_parameter_updates_per_event == model.config.ensemble_size
    assert budget.recurrent_advances_per_accepted_event == 1
    assert budget.replay_capacity == 0


@pytest.mark.parametrize(
    "key",
    [
        jr.key(0, impl="rbg"),
        jr.PRNGKey(0),
    ],
)
def test_init_rejects_keys_outside_the_typed_threefry_contract(key: jax.Array) -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    with pytest.raises(ValueError, match="typed scalar threefry2x32"):
        model.init(key)


_REAL_SCALAR_FIELDS = (
    "learning_rate",
    "variance_floor",
    "max_variance",
    "initialization_scale",
    "gradient_clip_norm",
    "max_raw_gradient_norm",
    "max_input_magnitude",
    "max_parameter_magnitude",
    "max_prediction_magnitude",
    "max_loss_magnitude",
    "bootstrap_probability",
)

_IN_DOMAIN_SCALARS = {
    "learning_rate": 0.01,
    "variance_floor": 1.0e-3,
    "max_variance": 100.0,
    "initialization_scale": 0.2,
    "gradient_clip_norm": 10.0,
    "max_raw_gradient_norm": 100_000.0,
    "max_input_magnitude": 1_000.0,
    "max_parameter_magnitude": 10_000.0,
    "max_prediction_magnitude": 10_000.0,
    "max_loss_magnitude": 100_000_000.0,
    "bootstrap_probability": 0.8,
}


class _FloatSpoof:
    """Not a Real at all, but reports ``float`` through ``__class__``."""

    def __init__(self, value: float) -> None:
        self._value = value

    @property
    def __class__(self) -> type[float]:  # type: ignore[override]
        return float

    def __float__(self) -> float:
        return self._value


class _RaisingFloatSpoof:
    """A ``__class__`` spoof whose ``__float__`` hook raises when trusted."""

    @property
    def __class__(self) -> type[float]:  # type: ignore[override]
        return float

    def __float__(self) -> float:
        raise RuntimeError("untrusted __float__ hook executed")


@pytest.mark.parametrize("field", _REAL_SCALAR_FIELDS)
def test_config_rejects_objects_that_only_spoof_float_through_class(field: str) -> None:
    """An in-domain host value must not smuggle a non-Real type past validation."""
    spoof = _FloatSpoof(_IN_DOMAIN_SCALARS[field])
    with pytest.raises(ValueError, match="real non-boolean"):
        _config(**{field: spoof})


@pytest.mark.parametrize("field", _REAL_SCALAR_FIELDS)
def test_config_raising_spoofed_scalar_stays_a_value_error(field: str) -> None:
    """A spoof with a raising ``__float__`` must not leak its raw exception."""
    with pytest.raises(ValueError, match="real non-boolean"):
        _config(**{field: _RaisingFloatSpoof()})


def test_config_rejects_an_initial_variance_bias_outside_the_parameter_bound() -> None:
    """The deterministic variance-head initializer must fit inside max_parameter_magnitude."""
    expected = (
        r"^initial variance bias magnitude 5\.75646[0-9]* exceeds max_parameter_magnitude=1\.0$"
    )
    with pytest.raises(ValueError, match=expected):
        _config(max_parameter_magnitude=1.0)


def test_init_refuses_to_return_a_state_it_would_reject() -> None:
    """A bound that admits the deterministic bias can still be breached by drawn kernels."""
    model = RecurrentLatentWorldModelEnsemble(
        _config(initialization_scale=50.0, max_parameter_magnitude=6.0)
    )
    with pytest.raises(
        ValueError,
        match=r"^initialized parameters exceed max_parameter_magnitude=6\.0; "
        r"lower initialization_scale or raise the bound$",
    ):
        model.init(jr.key(0))


def test_init_state_is_valid_for_every_accepted_default_scale() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    for seed in range(4):
        assert bool(model.state_valid(model.init(jr.key(seed))))


def test_initial_variance_bias_bound_is_exact_at_its_float32_endpoint() -> None:
    """The bound is compared against the stored float32 bias, not its binary64 origin."""
    default = _config()
    sink = float(np.float32(abs(default.initial_variance_logit)))
    assert default.initial_variance_bias_magnitude == sink
    assert sink != abs(default.initial_variance_logit)

    endpoint = RecurrentLatentWorldModelEnsemble(_config(max_parameter_magnitude=sink))
    state = endpoint.init(jr.key(0))
    assert bool(endpoint.state_valid(state))
    stored = float(jnp.max(jnp.abs(state.member_parameters[0].variance_bias)))
    assert stored == sink

    below = float(np.nextafter(np.float32(sink), np.float32(0.0)))
    with pytest.raises(ValueError, match="initial variance bias magnitude"):
        _config(max_parameter_magnitude=below)


def test_init_is_a_host_side_entry_point() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    with pytest.raises(jax.errors.TracerBoolConversionError):
        jax.jit(model.init)(jr.key(0))


def test_start_and_decide_are_read_only_predict_before_update_caches() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(0))
    original = jax.tree_util.tree_map(lambda value: value, state)
    start = model.start(state, OBSERVATION)
    decision = model.decide(state, start, ACTION)
    prediction = decision.prediction

    _assert_tree_equal(state, original)
    assert bool(start.valid)
    assert bool(decision.valid)
    np.testing.assert_array_equal(start.observation, OBSERVATION)
    np.testing.assert_array_equal(decision.observation, OBSERVATION)
    assert int(decision.action) == int(ACTION)
    assert prediction.member_raw_outputs.shape == (3, 8)
    assert prediction.member_mean_predictions.shape == (3, 4)
    assert prediction.member_next_hidden_states.shape == (3, 3)
    assert prediction.member_aleatoric_variances.shape == (3, 4)
    assert np.all(prediction.member_aleatoric_variances >= model.config.variance_floor)
    assert np.all(prediction.member_aleatoric_variances <= model.config.max_variance)
    assert np.all(prediction.member_continuations >= 0.0)
    assert np.all(prediction.member_continuations <= 1.0)
    assert bool(prediction.availability.prediction)
    assert not bool(prediction.warmup_ready)
    assert not bool(prediction.availability.epistemic)
    assert not bool(prediction.availability.aleatoric)
    assert float(prediction.aleatoric_uncertainty) > 0.0


def test_decide_preserves_legal_large_member_predictions_and_ensemble_means() -> None:
    """Finite heads must not collapse or overflow at a legal float32 bound."""
    model = RecurrentLatentWorldModelEnsemble(
        _config(
            max_parameter_magnitude=3.0e38,
            max_prediction_magnitude=3.0e38,
            max_loss_magnitude=3.0e38,
            uncertainty_warmup_steps=0,
        )
    )
    state = model.init(jr.key(23))
    mean_bias = jnp.asarray((2.0e38, 2.0e38, 2.0e38, 0.0), dtype=jnp.float32)
    members = tuple(
        member.replace(  # type: ignore[attr-defined]
            mean_kernel=jnp.zeros_like(member.mean_kernel),
            mean_bias=mean_bias,
        )
        for member in state.member_parameters
    )
    state = state.replace(member_parameters=members)  # type: ignore[attr-defined]

    decision = _decision(model, state, jnp.zeros((2,), dtype=jnp.float32))
    prediction = decision.prediction
    bound = model.config.max_prediction_magnitude
    expected = np.float32(bound * np.tanh(float(mean_bias[0]) / bound))

    assert bool(model.state_valid(state))
    assert bool(decision.valid)
    assert bool(prediction.valid)
    np.testing.assert_array_equal(
        prediction.member_raw_outputs[:, :3],
        np.full((3, 3), np.float32(2.0e38), dtype=np.float32),
    )
    np.testing.assert_allclose(
        prediction.member_mean_predictions[:, :3], expected, rtol=2.0e-7
    )
    np.testing.assert_allclose(prediction.mean_prediction[:3], expected, rtol=2.0e-7)
    np.testing.assert_array_equal(
        prediction.per_head_epistemic_variance[:3], np.zeros((3,), dtype=np.float32)
    )


@pytest.mark.parametrize("magnitude", [1.0e30, 1.0e38])
def test_scale_safe_mean_and_variance_is_zero_for_identical_large_values(
    magnitude: float,
) -> None:
    """Identical finite members have zero variance at any float32 scale."""
    values = jnp.full((3,), magnitude, dtype=jnp.float32)
    mean, variance = _scale_safe_mean_and_variance(values, axis=0)
    np.testing.assert_allclose(float(mean), magnitude, rtol=2.0e-7)
    assert float(variance) == 0.0


@pytest.mark.parametrize("members", [7, 9])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("with_variance", [False, True])
def test_scale_safe_means_keep_identical_float32_limits(
    members: int, axis: int, with_variance: bool,
) -> None:
    maximum = np.float32(np.finfo(np.float32).max)
    values = np.tile(np.asarray([maximum, -maximum], dtype=np.float32), (members, 1))
    if axis == 1:
        values = values.T
    expected = np.mean(values.astype(np.float64), axis=axis)
    if with_variance:
        mean, variance = jax.jit(
            lambda array: _scale_safe_mean_and_variance(array, axis=axis)
        )(jnp.asarray(values))
        np.testing.assert_array_equal(variance, np.zeros_like(expected))
    else:
        mean = jax.jit(lambda array: _scale_safe_mean(array, axis=axis))(jnp.asarray(values))
    np.testing.assert_array_equal(mean, expected)


@pytest.mark.parametrize("magnitude", [1.0e10, 1.0e18, 1.0e25])
@pytest.mark.parametrize("axis", [0, 1])
def test_scale_safe_variance_preserves_adjacent_float32_disagreement(
    magnitude: float, axis: int,
) -> None:
    base = np.float32(magnitude)
    neighbor = np.nextafter(base, np.float32(np.inf))
    members = np.asarray([base, base, neighbor], dtype=np.float32)
    values = np.stack([members, members[::-1]])
    if axis == 0:
        values = values.T
    _, variance = jax.jit(
        lambda array: _scale_safe_mean_and_variance(array, axis=axis)
    )(jnp.asarray(values))
    expected = np.var(values.astype(np.float64), axis=axis)
    np.testing.assert_allclose(variance, expected, rtol=2.0e-6)


def test_scale_safe_variance_preserves_large_heterogeneous_disagreement() -> None:
    values = np.asarray([-1e18, 1e18, 0.0], dtype=np.float32)
    mean, variance = jax.jit(
        lambda array: _scale_safe_mean_and_variance(array, axis=0)
    )(jnp.asarray(values))
    assert float(mean) == 0.0
    np.testing.assert_allclose(float(variance), np.var(values.astype(np.float64)), rtol=2.0e-6)


@pytest.mark.parametrize("magnitude", [1.0e30, 1.0e38])
def test_scale_safe_variance_keeps_unrepresentable_disagreement_nonfinite(
    magnitude: float,
) -> None:
    values = jnp.asarray([-magnitude, magnitude, 0.0], dtype=jnp.float32)
    _, variance = jax.jit(
        lambda array: _scale_safe_mean_and_variance(array, axis=0)
    )(values)
    assert np.isposinf(float(variance))


def test_decide_preserves_identical_large_member_predictions_at_1e30() -> None:
    """Identical large heads must stay a valid zero-disagreement prediction."""
    model = RecurrentLatentWorldModelEnsemble(
        _config(
            max_parameter_magnitude=1.0e35,
            max_prediction_magnitude=1.0e30,
            max_loss_magnitude=1.0e35,
            uncertainty_warmup_steps=0,
        )
    )
    state = model.init(jr.key(23))
    # atanh(0.5) * 1e30 saturates the heads to exactly 5e29, a magnitude
    # whose rounded scaled mean sits one ulp away from the inputs, while the
    # raw logits stay within max_prediction_magnitude.
    mean_bias = jnp.asarray(
        (5.493061443340549e29, 5.493061443340549e29, 5.493061443340549e29, 0.0),
        dtype=jnp.float32,
    )
    members = tuple(
        member.replace(  # type: ignore[attr-defined]
            mean_kernel=jnp.zeros_like(member.mean_kernel),
            mean_bias=mean_bias,
        )
        for member in state.member_parameters
    )
    state = state.replace(member_parameters=members)  # type: ignore[attr-defined]

    decision = _decision(model, state, jnp.zeros((2,), dtype=jnp.float32))
    prediction = decision.prediction

    assert bool(model.state_valid(state))
    assert bool(decision.valid)
    assert bool(prediction.valid)
    np.testing.assert_allclose(
        prediction.member_mean_predictions[:, :3], 5.0e29, rtol=2.0e-7
    )
    np.testing.assert_array_equal(
        prediction.per_head_epistemic_variance[:3], np.zeros((3,), dtype=np.float32)
    )


def test_nonboundary_update_commits_one_recurrent_advance_and_masked_nll_updates() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(0))
    decision = _decision(model, state)
    result = model.update(state, decision, _transition())

    assert bool(result.diagnostics.applied)
    assert bool(result.diagnostics.recurrent_advanced_once)
    assert not bool(result.diagnostics.recurrent_reset)
    assert int(result.state.event_count) == 1
    assert int(result.state.recurrent_advance_count) == 1
    assert int(result.state.boundary_count) == 0
    np.testing.assert_array_equal(
        result.state.member_hidden_states,
        decision.prediction.member_next_hidden_states,
    )
    np.testing.assert_array_equal(
        result.targets,
        jnp.asarray((0.75, 0.125, 0.5, 0.9), dtype=jnp.float32),
    )
    np.testing.assert_array_equal(
        result.prediction.member_raw_outputs,
        decision.prediction.member_raw_outputs,
    )
    np.testing.assert_array_equal(result.next_start_cache.observation, BOOTSTRAP)
    np.testing.assert_array_equal(
        result.state.member_update_counts,
        result.bootstrap_mask.astype(jnp.int32),
    )
    assert np.any(result.bootstrap_mask)
    assert np.any(~np.asarray(result.bootstrap_mask))
    for index, applied in enumerate(np.asarray(result.bootstrap_mask)):
        before = state.member_parameters[index]
        after = result.state.member_parameters[index]
        if applied:
            assert not np.array_equal(before.variance_bias, after.variance_bias)
        else:
            _assert_tree_equal(before, after)
    assert bool(result.representation_gradient_available)
    assert np.all(np.isfinite(result.representation_gradient))

    next_decision = model.decide(result.state, result.next_start_cache, ACTION)
    assert bool(next_decision.prediction.warmup_ready)
    assert bool(next_decision.prediction.availability.epistemic)
    assert bool(next_decision.prediction.availability.aleatoric)


@pytest.mark.parametrize(
    ("terminated", "truncated", "discount"),
    [(True, False, 0.0), (False, True, 0.9)],
)
def test_boundary_uses_final_target_then_reset_observation(
    terminated: bool,
    truncated: bool,
    discount: float,
) -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(2))
    decision = _decision(model, state)
    final_observation = jnp.asarray((3.0, 4.0), dtype=jnp.float32)
    reset_observation = jnp.asarray((-7.0, 8.0), dtype=jnp.float32)
    result = model.update(
        state,
        decision,
        _transition(
            discount=discount,
            terminated=terminated,
            truncated=truncated,
            bootstrap_observation=final_observation,
            next_decision_observation=reset_observation,
        ),
    )

    assert bool(result.diagnostics.applied)
    assert bool(result.diagnostics.recurrent_advanced_once)
    assert bool(result.diagnostics.recurrent_reset)
    np.testing.assert_array_equal(result.targets[:2], final_observation)
    np.testing.assert_array_equal(result.state.member_hidden_states, np.zeros((3, 3)))
    np.testing.assert_array_equal(result.next_start_cache.observation, reset_observation)
    assert int(result.state.boundary_count) == 1

    # The returned cache is exactly the reset-state/start cache, not a cache of
    # the final observation that supplied the learning target.
    fresh = model.start(result.state, reset_observation)
    _assert_tree_equal(result.next_start_cache, fresh)
    next_from_result = model.decide(result.state, result.next_start_cache, ACTION)
    next_from_fresh = model.decide(result.state, fresh, ACTION)
    _assert_tree_equal(next_from_result, next_from_fresh)


def test_off_boundary_reset_substitution_and_boundary_discount_errors_reject_atomically() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(3))
    decision = _decision(model, state)
    wrong_reset = jnp.asarray((-9.0, -9.0), dtype=jnp.float32)
    invalid_records = (
        _transition(next_decision_observation=wrong_reset),
        _transition(terminated=True, discount=0.9),
        _transition(truncated=True, discount=0.0),
    )
    for record in invalid_records:
        rejected = model.update(state, decision, record)
        assert bool(rejected.diagnostics.rejected)
        assert not bool(rejected.diagnostics.boundary_semantics_valid)
        _assert_tree_equal(rejected.state, state)
        assert not bool(rejected.prediction.availability.prediction)
        assert not bool(rejected.representation_gradient_available)


def test_member_gradient_validity_is_finiteness_only_not_a_raw_norm_ceiling() -> None:
    """Regression for issue #366.

    ``residual / variance`` scaling means a well-trained low-noise member can
    legally produce a per-member raw NLL gradient far above any fixed
    ``max_raw_gradient_norm`` ceiling on an ordinary in-bounds transition.
    ``gradient_clip_norm`` already bounds the committed step regardless of
    raw scale, so the finite-but-huge case must still apply, not reject.
    """
    model = RecurrentLatentWorldModelEnsemble(
        _config(gradient_clip_norm=1.0, max_raw_gradient_norm=5_000.0)
    )
    state = model.init(jr.key(20))
    decision = _decision(model, state)
    far_bootstrap = jnp.asarray((900.0, -900.0), dtype=jnp.float32)
    stopped_targets = jnp.concatenate((far_bootstrap, jnp.asarray((0.5, 0.9), dtype=jnp.float32)))
    member_norms = []
    for index in range(model.config.ensemble_size):
        _, gradient = jax.value_and_grad(model._member_nll)(  # noqa: SLF001
            state.member_parameters[index],
            state.member_hidden_states[index],
            OBSERVATION,
            ACTION,
            stopped_targets,
        )
        member_norms.append(float(_tree_l2_norm(gradient)))

    # The whole point of the regression: the raw gradient genuinely, legally
    # exceeds the configured ceiling before this fix would have rejected it.
    assert all(norm > model.config.max_raw_gradient_norm for norm in member_norms)

    result = model.update(
        state,
        decision,
        _transition(
            bootstrap_observation=far_bootstrap,
            next_decision_observation=far_bootstrap,
        ),
    )
    assert bool(result.diagnostics.applied)
    assert bool(jnp.all(result.diagnostics.member_gradients_valid))
    assert bool(result.diagnostics.candidate_state_valid)


def test_head_logits_are_not_gated_by_max_prediction_magnitude() -> None:
    """Head logits are not predictions, so the prediction bound must not veto them.

    The mean head reaches its target through ``M * tanh(logit / M)`` and the
    variance head through a sigmoid into ``[variance_floor, max_variance]``,
    so a logit beyond ``M`` is still an in-bounds prediction.  A member that
    learns a low-noise stream drives its variance logit below ``-M``, and
    because a rejection leaves state unchanged, gating the logits deadlocks
    the model (the failure mode of issue #366).
    """
    # The initial variance logit (-5.76) already exceeds a bound of 5.
    model = RecurrentLatentWorldModelEnsemble(_config(max_prediction_magnitude=5.0))
    assert abs(model.config.initial_variance_logit) > model.config.max_prediction_magnitude
    state = model.init(jr.key(0))
    decision = _decision(model, state)
    assert bool(decision.valid)
    assert bool(model.update(state, decision, _transition()).diagnostics.applied)

    # A low-noise member: variance near the floor, a mean at 0.83 * M.
    model = RecurrentLatentWorldModelEnsemble(_config(max_prediction_magnitude=10.0))
    state = model.init(jr.key(0))
    first_member = state.member_parameters[0]
    low_noise_member = cast(Any, first_member).replace(
        mean_bias=first_member.mean_bias.at[0].set(12.0),
        variance_bias=jnp.full_like(first_member.variance_bias, -10.5),
    )
    state = cast(Any, state).replace(
        member_parameters=(low_noise_member, *state.member_parameters[1:])
    )
    assert bool(model.state_valid(state))
    decision = _decision(model, state)
    prediction = decision.prediction
    assert float(jnp.max(jnp.abs(prediction.member_raw_outputs))) > 10.0
    assert float(jnp.max(jnp.abs(prediction.member_mean_predictions))) < 10.0
    assert float(jnp.min(prediction.member_aleatoric_variances)) > model.config.variance_floor
    assert bool(decision.valid)
    assert bool(model.update(state, decision, _transition()).diagnostics.applied)


def test_finite_low_variance_gradients_are_clipped_instead_of_rejected() -> None:
    """A representable tree norm must survive overflow in the square reduction."""
    model = RecurrentLatentWorldModelEnsemble(
        _config(
            variance_floor=1.0e-25,
            max_variance=1.0,
            gradient_clip_norm=1.0,
            max_raw_gradient_norm=3.0e38,
            max_loss_magnitude=3.0e38,
        )
    )
    state = model.init(jr.key(24))
    state = state.replace(  # type: ignore[attr-defined]
        member_parameters=tuple(
            parameters.replace(  # type: ignore[attr-defined]
                variance_bias=jnp.full_like(parameters.variance_bias, -35.0)
            )
            for parameters in state.member_parameters
        )
    )
    decision = _decision(model, state)
    far_bootstrap = jnp.asarray((900.0, -900.0), dtype=jnp.float32)
    stopped_targets = jnp.concatenate(
        (far_bootstrap, jnp.asarray((0.5, 0.9), dtype=jnp.float32))
    )
    _, gradient = jax.value_and_grad(model._member_nll)(  # noqa: SLF001
        state.member_parameters[0],
        state.member_hidden_states[0],
        OBSERVATION,
        ACTION,
        stopped_targets,
    )

    gradient_leaves = jax.tree_util.tree_leaves(gradient)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in gradient_leaves)
    direct_norm = jnp.sqrt(
        jnp.sum(jnp.stack([jnp.sum(jnp.square(leaf)) for leaf in gradient_leaves]))
    )
    assert bool(jnp.isinf(direct_norm))
    assert bool(jnp.isfinite(_tree_l2_norm(gradient)))

    result = model.update(
        state,
        decision,
        _transition(
            bootstrap_observation=far_bootstrap,
            next_decision_observation=far_bootstrap,
        ),
    )
    assert bool(result.diagnostics.applied)
    assert bool(jnp.all(result.diagnostics.member_gradients_valid))
    assert bool(result.diagnostics.representation_gradient_valid)
    assert bool(result.diagnostics.candidate_state_valid)


def test_late_numeric_rejection_returns_a_retryable_authoritative_cache() -> None:
    """A trusted off-boundary event may recover after a late numerical veto."""
    model = RecurrentLatentWorldModelEnsemble(
        _config(
            gradient_clip_norm=1.0,
            max_raw_gradient_norm=1.0,
            max_loss_magnitude=1.0e8,
        )
    )
    state = model.init(jr.key(21))
    decision = _decision(model, state)
    far_bootstrap = jnp.asarray((50.0, -50.0), dtype=jnp.float32)

    rejected = model.update(
        state,
        decision,
        _transition(
            bootstrap_observation=far_bootstrap,
            next_decision_observation=far_bootstrap,
        ),
    )
    assert bool(rejected.diagnostics.rejected)
    assert bool(rejected.diagnostics.state_valid)
    assert bool(rejected.diagnostics.cache_valid)
    assert bool(rejected.diagnostics.input_valid)
    assert bool(rejected.diagnostics.ownership_valid)
    assert bool(rejected.diagnostics.boundary_semantics_valid)
    assert bool(rejected.diagnostics.capacity_available)
    assert bool(rejected.diagnostics.cached_prediction_exact)
    assert bool(rejected.diagnostics.predictions_valid)
    assert not bool(rejected.diagnostics.representation_gradient_valid)
    _assert_tree_equal(rejected.state, state)

    assert bool(rejected.next_start_cache.valid)
    np.testing.assert_array_equal(rejected.next_start_cache.observation, far_bootstrap)
    np.testing.assert_array_equal(
        rejected.next_start_cache.owner_hidden_states, state.member_hidden_states
    )
    assert int(rejected.next_start_cache.owner_event_count) == int(state.event_count)

    # Prove the chain is genuinely un-poisoned: decide/update from the
    # recovered cache work normally, evaluated on their own merits.
    next_decision = model.decide(state, rejected.next_start_cache, ACTION)
    assert bool(next_decision.valid)
    recovered = model.update(
        state,
        next_decision,
        _transition(
            observation=far_bootstrap,
            bootstrap_observation=far_bootstrap,
            next_decision_observation=far_bootstrap,
        ),
    )
    assert bool(recovered.diagnostics.applied)


def test_stale_decision_cannot_launder_a_new_observation_into_an_owned_cache() -> None:
    """A locally valid cache flag is not authority to mint the next owner."""
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(22))
    decision = _decision(model, state)
    stale_decision = cast(Any, decision).replace(
        owner_event_count=decision.owner_event_count + jnp.int32(1)
    )
    untrusted_next = jnp.asarray((7.0, -8.0), dtype=jnp.float32)

    rejected = model.update(
        state,
        stale_decision,
        _transition(
            bootstrap_observation=untrusted_next,
            next_decision_observation=untrusted_next,
        ),
    )
    assert bool(rejected.diagnostics.state_valid)
    assert bool(rejected.diagnostics.cache_valid)
    assert bool(rejected.diagnostics.input_valid)
    assert not bool(rejected.diagnostics.ownership_valid)
    assert not bool(rejected.next_start_cache.valid)
    assert not bool(model.decide(state, rejected.next_start_cache, ACTION).valid)


def test_invalid_transition_or_boundary_cannot_mint_a_recovery_cache() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(23))
    decision = _decision(model, state)
    nonfinite_next = jnp.asarray((jnp.inf, 0.0), dtype=jnp.float32)
    wrong_reset = jnp.asarray((-9.0, -9.0), dtype=jnp.float32)

    invalid_input = model.update(
        state,
        decision,
        _transition(
            bootstrap_observation=nonfinite_next,
            next_decision_observation=nonfinite_next,
        ),
    )
    assert not bool(invalid_input.diagnostics.input_valid)
    assert not bool(invalid_input.next_start_cache.valid)

    invalid_boundary = model.update(
        state,
        decision,
        _transition(next_decision_observation=wrong_reset),
    )
    assert not bool(invalid_boundary.diagnostics.boundary_semantics_valid)
    assert not bool(invalid_boundary.next_start_cache.valid)


def test_tampered_cached_prediction_cannot_mint_a_recovery_cache() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(24))
    decision = _decision(model, state)
    tampered_prediction = cast(Any, decision.prediction).replace(
        mean_reward=decision.prediction.mean_reward + jnp.float32(1.0)
    )
    tampered_decision = cast(Any, decision).replace(prediction=tampered_prediction)

    rejected = model.update(state, tampered_decision, _transition())
    assert bool(rejected.diagnostics.ownership_valid)
    assert not bool(rejected.diagnostics.cached_prediction_exact)
    assert not bool(rejected.next_start_cache.valid)


def test_late_boundary_rejection_cannot_skip_the_required_recurrent_reset() -> None:
    model = RecurrentLatentWorldModelEnsemble(
        _config(
            gradient_clip_norm=1.0,
            max_raw_gradient_norm=1.0,
            max_loss_magnitude=1.0e8,
        )
    )
    state = model.init(jr.key(25))
    decision = _decision(model, state)
    far_bootstrap = jnp.asarray((50.0, -50.0), dtype=jnp.float32)
    reset_observation = jnp.asarray((-2.0, 3.0), dtype=jnp.float32)

    rejected = model.update(
        state,
        decision,
        _transition(
            discount=0.0,
            terminated=True,
            bootstrap_observation=far_bootstrap,
            next_decision_observation=reset_observation,
        ),
    )
    assert bool(rejected.diagnostics.boundary_semantics_valid)
    assert bool(rejected.diagnostics.cached_prediction_exact)
    assert not bool(rejected.diagnostics.representation_gradient_valid)
    assert not bool(rejected.next_start_cache.valid)


def test_state_invalid_rejection_still_returns_a_non_recoverable_cache() -> None:
    """A corrupt/invalid *state* must not be re-owned as if it were legal."""
    model = RecurrentLatentWorldModelEnsemble(_config())
    valid_state = model.init(jr.key(26))
    valid_decision = _decision(model, valid_state)
    corrupt_state = cast(Any, valid_state).replace(event_count=jnp.asarray(1, dtype=jnp.int32))
    assert not bool(model.state_valid(corrupt_state))

    result = model.update(corrupt_state, valid_decision, _transition())
    assert not bool(result.diagnostics.state_valid)
    assert bool(result.diagnostics.rejected)
    assert not bool(result.next_start_cache.valid)


def test_exact_observation_action_and_cache_ownership_reject_stale_or_tampered_inputs() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(4))
    decision = _decision(model, state)
    accepted = model.update(state, decision, _transition())
    assert bool(accepted.diagnostics.applied)

    stale = model.update(accepted.state, decision, _transition())
    assert not bool(stale.diagnostics.ownership_valid)
    _assert_tree_equal(stale.state, accepted.state)

    mismatched_observation = model.update(
        state,
        decision,
        _transition(observation=jnp.asarray((0.25, -0.25), dtype=jnp.float32)),
    )
    assert not bool(mismatched_observation.diagnostics.ownership_valid)
    _assert_tree_equal(mismatched_observation.state, state)

    mismatched_action = model.update(
        state,
        decision,
        _transition(action=jnp.asarray(0, dtype=jnp.int32)),
    )
    assert not bool(mismatched_action.diagnostics.ownership_valid)
    _assert_tree_equal(mismatched_action.state, state)

    tampered_prediction = cast(Any, decision.prediction).replace(
        mean_reward=decision.prediction.mean_reward + 1.0
    )
    tampered_cache = cast(Any, decision).replace(prediction=tampered_prediction)
    tampered = model.update(state, tampered_cache, _transition())
    assert not bool(tampered.diagnostics.cached_prediction_exact)
    _assert_tree_equal(tampered.state, state)

    # A state whose member_parameters were replaced out of band (e.g. an
    # ensemble-member substitution) without also advancing event_count or
    # member_hidden_states must not be accepted just because the decision
    # cache's other ownership fields still match and the replayed
    # prediction happens to come out identical.
    first_member = state.member_parameters[0]
    replaced_first_member = cast(Any, first_member).replace(
        gate_kernel=first_member.gate_kernel.at[:, 0].add(jnp.float32(1.0))
    )
    replaced_state = cast(Any, state).replace(
        member_parameters=(replaced_first_member, *state.member_parameters[1:])
    )
    assert bool(model.state_valid(replaced_state))
    replaced_parameters_result = model.update(replaced_state, decision, _transition())
    assert not bool(replaced_parameters_result.diagnostics.ownership_valid)
    _assert_tree_equal(replaced_parameters_result.state, replaced_state)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda record: record.replace(reward=jnp.asarray(jnp.nan, dtype=jnp.float32)),
        lambda record: record.replace(
            bootstrap_observation=jnp.asarray((1.0e6, 0.0), dtype=jnp.float32)
        ),
        lambda record: record.replace(action=jnp.asarray(5, dtype=jnp.int32)),
    ],
)
def test_invalid_numeric_inputs_preserve_every_state_leaf_and_rng(
    mutate: Callable[[RecurrentLatentTransitionRecord], RecurrentLatentTransitionRecord],
) -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(5))
    decision = _decision(model, state)
    rejected = model.update(state, decision, mutate(_transition()))
    assert bool(rejected.diagnostics.rejected)
    assert not bool(rejected.diagnostics.input_valid) or not bool(
        rejected.diagnostics.ownership_valid
    )
    _assert_tree_equal(rejected.state, state)
    np.testing.assert_array_equal(
        jr.key_data(rejected.state.bootstrap_key),
        jr.key_data(state.bootstrap_key),
    )


def test_capacity_exhaustion_is_a_strict_noop() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config(max_updates=1, uncertainty_warmup_steps=0))
    initial = model.init(jr.key(6))
    first = model.update(initial, _decision(model, initial), _transition())
    assert bool(first.diagnostics.applied)
    second_decision = model.decide(first.state, first.next_start_cache, ACTION)
    second = model.update(
        first.state,
        second_decision,
        _transition(observation=BOOTSTRAP),
    )
    assert not bool(second.diagnostics.capacity_available)
    assert bool(second.diagnostics.rejected)
    _assert_tree_equal(second.state, first.state)


def test_dynamically_corrupt_state_is_an_atomic_noop_including_rng() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    valid_state = model.init(jr.key(61))
    valid_decision = _decision(model, valid_state)

    counter_corrupt = cast(Any, valid_state).replace(event_count=jnp.asarray(1, dtype=jnp.int32))
    nan_parameters = cast(Any, valid_state.member_parameters[0]).replace(
        mean_bias=valid_state.member_parameters[0].mean_bias.at[0].set(jnp.nan)
    )
    nan_corrupt = cast(Any, valid_state).replace(
        member_parameters=(nan_parameters, *valid_state.member_parameters[1:])
    )
    overbound_parameters = cast(Any, valid_state.member_parameters[0]).replace(
        mean_bias=valid_state.member_parameters[0]
        .mean_bias.at[0]
        .set(model.config.max_parameter_magnitude + 1.0)
    )
    overbound_corrupt = cast(Any, valid_state).replace(
        member_parameters=(overbound_parameters, *valid_state.member_parameters[1:])
    )

    for corrupt_state in (counter_corrupt, nan_corrupt, overbound_corrupt):
        assert not bool(model.state_valid(corrupt_state))
        result = model.update(corrupt_state, valid_decision, _transition())
        assert not bool(result.diagnostics.state_valid)
        assert bool(result.diagnostics.rejected)
        _assert_tree_equal(result.state, corrupt_state)
        np.testing.assert_array_equal(
            jr.key_data(result.state.bootstrap_key),
            jr.key_data(corrupt_state.bootstrap_key),
        )
        assert int(result.state.event_count) == int(corrupt_state.event_count)
        assert int(result.state.recurrent_advance_count) == int(
            corrupt_state.recurrent_advance_count
        )


def test_representation_gradient_is_the_frozen_target_causal_nll_derivative() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(7))
    decision = _decision(model, state)
    result = model.update(state, decision, _transition())
    stopped_targets = jax.lax.stop_gradient(result.targets)

    def objective(observation: jax.Array) -> jax.Array:
        losses = [
            model._member_nll(  # noqa: SLF001 - this is the exact internal contract under test
                state.member_parameters[index],
                state.member_hidden_states[index],
                observation,
                ACTION,
                stopped_targets,
            )
            for index in range(model.config.ensemble_size)
        ]
        return jnp.mean(jnp.stack(losses))

    expected = jax.grad(objective)(OBSERVATION)
    np.testing.assert_allclose(result.representation_gradient, expected, rtol=1e-6, atol=1e-6)


def test_jit_and_scan_match_sequential_cache_state_and_outputs() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config(uncertainty_warmup_steps=0))
    initial = model.init(jr.key(8))
    initial_cache = model.start(initial, OBSERVATION)
    rewards = jnp.asarray((0.1, -0.2, 0.3), dtype=jnp.float32)
    next_observations = jnp.asarray(((0.1, 0.2), (0.3, -0.4), (0.5, 0.6)), dtype=jnp.float32)

    def one_step(
        carry: tuple[RecurrentLatentWorldModelEnsembleState, Any],
        values: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[RecurrentLatentWorldModelEnsembleState, Any], tuple[jax.Array, ...]]:
        state, start_cache = carry
        reward, next_observation = values
        decision = model.decide(state, start_cache, ACTION)
        transition = RecurrentLatentTransitionRecord(
            observation=start_cache.observation,
            action=ACTION,
            reward=reward,
            discount=jnp.asarray(0.9, dtype=jnp.float32),
            terminated=jnp.asarray(False, dtype=jnp.bool_),
            truncated=jnp.asarray(False, dtype=jnp.bool_),
            bootstrap_observation=next_observation,
            next_decision_observation=next_observation,
        )
        result = model.update(state, decision, transition)
        return (result.state, result.next_start_cache), (
            result.mean_negative_log_likelihood,
            result.representation_gradient,
            result.bootstrap_mask,
            result.diagnostics.applied,
        )

    scan_carry, scan_outputs = jax.jit(
        lambda state, cache: jax.lax.scan(
            one_step,
            (state, cache),
            (rewards, next_observations),
        )
    )(initial, initial_cache)

    sequential_carry: tuple[RecurrentLatentWorldModelEnsembleState, Any] = (
        initial,
        initial_cache,
    )
    sequential_outputs: list[tuple[jax.Array, ...]] = []
    for values in zip(rewards, next_observations, strict=True):
        sequential_carry, outputs = one_step(sequential_carry, values)
        sequential_outputs.append(outputs)
    stacked_outputs = jax.tree_util.tree_map(lambda *items: jnp.stack(items), *sequential_outputs)

    _assert_tree_close(scan_carry, sequential_carry)
    _assert_tree_close(scan_outputs, stacked_outputs)


def test_digest_bound_checkpoint_roundtrip_preserves_exact_future_stream(tmp_path: Path) -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    initial = model.init(jr.key(9))
    first = model.update(initial, _decision(model, initial), _transition())
    checkpoint = tmp_path / "recurrent-ensemble.ckpt"
    save_recurrent_latent_world_model_ensemble_checkpoint(model, first.state, checkpoint)
    restored_model, restored_state = load_recurrent_latent_world_model_ensemble_checkpoint(
        checkpoint
    )
    assert restored_model.to_config() == model.to_config()
    assert restored_model.resource_budget(restored_state) == model.resource_budget(first.state)
    _assert_tree_equal(restored_state, first.state)

    next_record = _transition(observation=BOOTSTRAP)
    original_next = model.update(
        first.state,
        model.decide(first.state, first.next_start_cache, ACTION),
        next_record,
    )
    restored_start = restored_model.start(restored_state, BOOTSTRAP)
    restored_next = restored_model.update(
        restored_state,
        restored_model.decide(restored_state, restored_start, ACTION),
        next_record,
    )
    _assert_tree_equal(original_next, restored_next)


def test_internal_templates_ignore_the_ambient_prng_default(tmp_path: Path) -> None:
    checkpoint = tmp_path / "ambient-rbg.ckpt"
    with jax.default_prng_impl("rbg"):
        model = RecurrentLatentWorldModelEnsemble(_config())
        state = model.init(jr.key(9, impl="threefry2x32"))
        budget = model.resource_budget()
        save_recurrent_latent_world_model_ensemble_checkpoint(model, state, checkpoint)
        restored_model, restored_state = (
            load_recurrent_latent_world_model_ensemble_checkpoint(checkpoint)
        )

    assert budget.bootstrap_prng_uint32_scalars == 2
    assert str(jr.key_impl(restored_state.bootstrap_key)) == "threefry2x32"
    assert bool(restored_model.state_valid(restored_state))
    _assert_tree_equal(restored_state, state)


def test_checkpoint_restore_does_not_depend_on_an_unrelated_template_draw(
    tmp_path: Path,
) -> None:
    """A valid persisted draw must restore even when the default template draw is invalid."""
    model = RecurrentLatentWorldModelEnsemble(
        _config(initialization_scale=5.0, max_parameter_magnitude=8.0)
    )
    state = model.init(jr.key(3))
    assert bool(model.state_valid(state))
    with pytest.raises(ValueError, match="initialized parameters exceed"):
        model.init(jr.key(0))

    checkpoint = tmp_path / "seed-dependent-init.ckpt"
    save_recurrent_latent_world_model_ensemble_checkpoint(model, state, checkpoint)

    restored_model, restored_state = load_recurrent_latent_world_model_ensemble_checkpoint(
        checkpoint
    )
    assert restored_model.to_config() == model.to_config()
    _assert_tree_equal(restored_state, state)


def test_checkpoint_rejects_metadata_config_and_resource_tampering(tmp_path: Path) -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(91))
    source = tmp_path / "source.ckpt"
    save_recurrent_latent_world_model_ensemble_checkpoint(model, state, source)

    def tamper_copy(name: str) -> tuple[Path, Path, dict[str, Any]]:
        destination = tmp_path / name
        shutil.copytree(source, destination)
        metadata_path = destination / "metadata" / "metadata"
        payload = cast(dict[str, Any], json.loads(metadata_path.read_text(encoding="utf-8")))
        return destination, metadata_path, payload

    metadata_checkpoint, metadata_path, metadata = tamper_copy("metadata.ckpt")
    metadata["unregistered_claim"] = True
    metadata_path.write_text(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="metadata fields"):
        load_recurrent_latent_world_model_ensemble_checkpoint(metadata_checkpoint)

    config_checkpoint, config_path, config_metadata = tamper_copy("config.ckpt")
    model_config = cast(dict[str, Any], config_metadata["model_config"])
    nested_config = cast(dict[str, Any], model_config["config"])
    nested_config["task_id"] = 4
    canonical_config = json.dumps(
        model_config,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    config_metadata["config_sha256"] = hashlib.sha256(canonical_config).hexdigest()
    config_path.write_text(
        json.dumps(config_metadata, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="config fields"):
        load_recurrent_latent_world_model_ensemble_checkpoint(config_checkpoint)

    resource_checkpoint, resource_path, resource_metadata = tamper_copy("resource.ckpt")
    resource_budget = cast(dict[str, Any], resource_metadata["resource_budget"])
    resource_budget["persistent_state_bytes"] += 4
    resource_path.write_text(
        json.dumps(resource_metadata, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="resource budget"):
        load_recurrent_latent_world_model_ensemble_checkpoint(resource_checkpoint)


def test_checkpoint_rejects_float_aliased_resource_budget(tmp_path: Path) -> None:
    """A float-aliased resource-budget scalar must not load as its int value."""
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(91))
    source = tmp_path / "source.ckpt"
    save_recurrent_latent_world_model_ensemble_checkpoint(model, state, source)

    destination = tmp_path / "float-aliased.ckpt"
    shutil.copytree(source, destination)
    metadata_path = destination / "metadata" / "metadata"
    metadata = cast(dict[str, Any], json.loads(metadata_path.read_text(encoding="utf-8")))
    resource_budget = cast(dict[str, Any], metadata["resource_budget"])
    resource_budget["persistent_state_bytes"] = float(
        resource_budget["persistent_state_bytes"]
    )
    metadata_path.write_text(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="resource budget"):
        load_recurrent_latent_world_model_ensemble_checkpoint(destination)


def test_static_shape_and_dtype_contracts_fail_before_compiled_execution() -> None:
    model = RecurrentLatentWorldModelEnsemble(_config())
    state = model.init(jr.key(10))
    with pytest.raises(ValueError, match="shape"):
        model.start(state, jnp.asarray((1.0,), dtype=jnp.float32))
    start = model.start(state, OBSERVATION)
    with pytest.raises(ValueError, match="dtype"):
        model.decide(state, start, jnp.asarray(1.0, dtype=jnp.float32))
    decision = model.decide(state, start, ACTION)
    bad_record = cast(Any, _transition()).replace(
        terminated=jnp.asarray(0, dtype=jnp.int32),
    )
    with pytest.raises(ValueError, match="dtype"):
        model.update(state, decision, bad_record)


def test_transition_schema_contains_no_task_or_regime_channel() -> None:
    fields = {
        field.name for field in dataclasses.fields(cast(Any, RecurrentLatentTransitionRecord))
    }
    assert fields == {
        "observation",
        "action",
        "reward",
        "discount",
        "terminated",
        "truncated",
        "bootstrap_observation",
        "next_decision_observation",
    }
    assert not ({"task_id", "regime_id"} & fields)


def test_recurrent_ensemble_config_rejects_booleans() -> None:
    with pytest.raises(ValueError, match="observation_dim"):
        RecurrentLatentWorldModelEnsembleConfig(observation_dim=True, n_actions=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_actions"):
        RecurrentLatentWorldModelEnsembleConfig(observation_dim=2, n_actions=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="latent_dim"):
        RecurrentLatentWorldModelEnsembleConfig(observation_dim=2, n_actions=2, latent_dim=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ensemble_size"):
        RecurrentLatentWorldModelEnsembleConfig(observation_dim=2, n_actions=2, ensemble_size=2.0)  # type: ignore[arg-type]


def test_recurrent_ensemble_config_accepts_numpy_integers() -> None:
    cfg = RecurrentLatentWorldModelEnsembleConfig(
        observation_dim=np.int32(4),
        n_actions=np.int64(2),
        latent_dim=np.uint16(8),
        ensemble_size=np.int32(3),
        uncertainty_warmup_steps=np.uint8(2),
    )
    assert type(cfg.observation_dim) is int
    assert type(cfg.n_actions) is int
    assert type(cfg.latent_dim) is int
    assert type(cfg.ensemble_size) is int
    assert type(cfg.uncertainty_warmup_steps) is int
    assert cfg.observation_dim == 4
    assert cfg.n_actions == 2
    assert cfg.latent_dim == 8
    assert cfg.ensemble_size == 3
    assert cfg.uncertainty_warmup_steps == 2


@pytest.mark.parametrize(
    "integer_type",
    (
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.longlong,
        np.ulonglong,
    ),
)
def test_recurrent_ensemble_config_canonicalizes_every_integer_field(
    integer_type,
) -> None:
    cfg = RecurrentLatentWorldModelEnsembleConfig(
        observation_dim=integer_type(4),
        n_actions=integer_type(2),
        latent_dim=integer_type(8),
        ensemble_size=integer_type(3),
        max_updates=integer_type(4),
        uncertainty_warmup_steps=integer_type(2),
    )

    assert all(
        type(getattr(cfg, field)) is int
        for field in (
            "observation_dim",
            "n_actions",
            "latent_dim",
            "ensemble_size",
            "max_updates",
            "uncertainty_warmup_steps",
        )
    )
    assert RecurrentLatentWorldModelEnsembleConfig.from_config(cfg.to_config()) == cfg


@pytest.mark.parametrize("value", [True, np.bool_(True), 1.0, "1", 0, -1, 2**31])
def test_recurrent_ensemble_config_rejects_invalid_integer_domains(value: object) -> None:
    with pytest.raises(ValueError, match="observation_dim"):
        _config(observation_dim=value)


@pytest.mark.parametrize("value", [True, np.bool_(True), 1.0, "1", -1, 5, 2**31])
def test_recurrent_ensemble_config_rejects_invalid_warmup_domains(value: object) -> None:
    with pytest.raises(ValueError, match="uncertainty_warmup_steps"):
        _config(max_updates=4, uncertainty_warmup_steps=value)


def test_recurrent_ensemble_config_rejects_non_dict_schema_containers() -> None:
    config = _config()
    payload = config.to_config()
    with pytest.raises(ValueError, match="actual dict"):
        RecurrentLatentWorldModelEnsembleConfig.from_config(
            type("ConfigDict", (dict,), {})(payload)
        )

    model_payload = RecurrentLatentWorldModelEnsemble(config).to_config()
    with pytest.raises(ValueError, match="actual dict"):
        RecurrentLatentWorldModelEnsemble.from_config(
            type("ModelDict", (dict,), {})(model_payload)
        )


def test_recurrent_ensemble_config_rejects_derived_resource_overflow() -> None:
    with pytest.raises(ValueError, match="persistent state"):
        _config(observation_dim=3_000_000)



@pytest.mark.parametrize("disable_jit", [True, False])
@pytest.mark.parametrize("magnitude", [2.0e38, -2.0e38, 1.0, 1.1754943508222875e-38])
def test_public_decision_retains_finite_raw_member_mean(
    disable_jit: bool, magnitude: float
) -> None:
    model = RecurrentLatentWorldModelEnsemble(_config(
        ensemble_size=2, max_prediction_magnitude=2.5e38,
        max_parameter_magnitude=2.5e38,
    ))
    state = model.init(jr.key(0))
    members = tuple(dataclasses.replace(
        member, mean_kernel=jnp.zeros_like(member.mean_kernel),
        mean_bias=jnp.zeros_like(member.mean_bias).at[-1].set(magnitude),
    ) for member in state.member_parameters)
    state = dataclasses.replace(state, member_parameters=members)
    with jax.disable_jit(disable_jit):
        decision = _decision(model, state)
        assert bool(decision.valid)
        raw = np.asarray(decision.prediction.member_raw_outputs)
        np.testing.assert_array_equal(raw[:, 3], np.full(2, magnitude, dtype=np.float32))
        assert float(decision.prediction.mean_raw_output[3]) == float(np.float32(magnitude))
        assert np.all(np.isfinite(np.asarray(decision.prediction.mean_raw_output)))


@pytest.mark.parametrize("disable_jit", [True, False])
def test_public_decision_mean_raw_finite_at_float32_max_with_25_members(
    disable_jit: bool,
) -> None:
    # float32(max / 25) rounds up, so a scaled-sum recovery of the raw
    # mean overflows even though every member logit is finite.
    magnitude = float(np.finfo(np.float32).max)
    model = RecurrentLatentWorldModelEnsemble(_config(
        ensemble_size=25,
        max_parameter_magnitude=magnitude,
    ))
    state = model.init(jr.key(0))
    members = tuple(dataclasses.replace(
        member, mean_kernel=jnp.zeros_like(member.mean_kernel),
        mean_bias=jnp.zeros_like(member.mean_bias).at[-1].set(magnitude),
    ) for member in state.member_parameters)
    state = dataclasses.replace(state, member_parameters=members)
    with jax.disable_jit(disable_jit):
        decision = _decision(model, state)
        assert bool(decision.valid)
        raw = np.asarray(decision.prediction.member_raw_outputs)
        np.testing.assert_array_equal(
            raw[:, 3], np.full(25, magnitude, dtype=np.float32)
        )
        assert float(decision.prediction.mean_raw_output[3]) == magnitude
        assert np.all(np.isfinite(np.asarray(decision.prediction.mean_raw_output)))


def test_recurrent_ensemble_config_rejects_huge_int_scalar_with_value_error() -> None:
    with pytest.raises(ValueError, match="learning_rate"):
        _config(learning_rate=10**400)


def test_scale_safe_mean_preserves_normal_mantissa_near_subnormal_boundary() -> None:
    x = jnp.full((3,), jnp.float32(1.5e-38), dtype=jnp.float32)
    result = float(_scale_safe_mean(x, axis=0))
    expected = float(np.float64(np.float32(1.5e-38)))
    assert np.isclose(result, expected, rtol=1e-6)


def test_member_nll_and_update_accept_large_residuals_with_large_variance() -> None:
    model = RecurrentLatentWorldModelEnsemble(
        _config(
            ensemble_size=2,
            bootstrap_probability=0.999999,
            max_prediction_magnitude=3.0e38,
            max_parameter_magnitude=3.0e38,
            max_loss_magnitude=1.0e5,
            max_raw_gradient_norm=1.0e5,
            max_variance=1.0e38,
            variance_floor=1.0e37,
        )
    )
    state = model.init(jr.key(0))
    mean_bias = jnp.asarray((2.0e19, 2.0e19, 2.0e19, 0.0), dtype=jnp.float32)
    members = tuple(
        member.replace(  # type: ignore[attr-defined]
            mean_kernel=jnp.zeros_like(member.mean_kernel),
            mean_bias=mean_bias,
            variance_kernel=jnp.zeros_like(member.variance_kernel),
            variance_bias=jnp.full_like(member.variance_bias, 88.0),
        )
        for member in state.member_parameters
    )
    state = state.replace(member_parameters=members)  # type: ignore[attr-defined]
    decision = _decision(model, state)
    result = model.update(state, decision, _transition())
    assert bool(result.diagnostics.applied)
    assert bool(jnp.all(jnp.isfinite(result.member_negative_log_likelihoods)))
    assert bool(jnp.all(result.diagnostics.member_gradients_valid))


def test_update_applies_clipped_step_when_lr_times_clip_ratio_underflows() -> None:
    model = RecurrentLatentWorldModelEnsemble(
        _config(
            ensemble_size=2,
            bootstrap_probability=0.999999,
            learning_rate=1.0e-18,
            gradient_clip_norm=1.0e-18,
            max_raw_gradient_norm=1.0e30,
            max_loss_magnitude=1.0e30,
            max_prediction_magnitude=3.0e38,
            max_parameter_magnitude=3.0e38,
            variance_floor=1.0e-12,
            max_variance=1.0,
        )
    )
    state = model.init(jr.key(0))
    members = tuple(
        member.replace(  # type: ignore[attr-defined]
            mean_kernel=jnp.zeros_like(member.mean_kernel),
            mean_bias=jnp.zeros_like(member.mean_bias).at[0].set(1.0e-30),
            variance_kernel=jnp.zeros_like(member.variance_kernel),
            variance_bias=jnp.full_like(member.variance_bias, -30.0),
        )
        for member in state.member_parameters
    )
    state = state.replace(member_parameters=members)  # type: ignore[attr-defined]
    decision = _decision(model, state)
    result = model.update(state, decision, _transition())
    assert bool(result.diagnostics.applied)
    applied_idx = int(np.flatnonzero(np.asarray(result.bootstrap_mask))[0])
    before_bias = float(state.member_parameters[applied_idx].mean_bias[0])
    after_bias = float(result.state.member_parameters[applied_idx].mean_bias[0])
    assert after_bias != before_bias


def test_scaled_tanh_gradient_is_unit_at_zero_and_finite_near_float32_max() -> None:
    model = RecurrentLatentWorldModelEnsemble(
        _config(
            ensemble_size=2,
            max_prediction_magnitude=2.0e38,
            max_parameter_magnitude=2.5e38,
        )
    )
    state = model.init(jr.key(0))
    p0 = state.member_parameters[0].replace(  # type: ignore[attr-defined]
        mean_kernel=jnp.zeros_like(state.member_parameters[0].mean_kernel),
        mean_bias=jnp.zeros_like(state.member_parameters[0].mean_bias),
    )
    grad_fn = jax.grad(
        lambda bias: model._member_predict(
            p0.replace(mean_bias=bias),  # type: ignore[attr-defined]
            state.member_hidden_states[0],
            OBSERVATION,
            ACTION,
        )[2][0]
    )
    grad_at_zero = grad_fn(jnp.zeros((4,), dtype=jnp.float32))
    assert float(grad_at_zero[0]) == 1.0
    grad_at_nonzero = grad_fn(jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float32))
    assert float(grad_at_nonzero[0]) == 1.0
    grad_at_large = grad_fn(jnp.asarray((2.3e38, 0.0, 0.0, 0.0), dtype=jnp.float32))
    expected_unit = jnp.tanh(jnp.float32(1.15))
    assert bool(jnp.isclose(grad_at_large[0], 1.0 - expected_unit**2, rtol=1.0e-5))
