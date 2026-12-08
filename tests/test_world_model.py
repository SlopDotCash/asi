"""Tests for the online one-step world model."""

from __future__ import annotations

import dataclasses

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from alberta_framework.core.world_model import (
    ActionConditionedWorldModel,
    ActionConditionedWorldModelConfig,
    OneStepWorldModel,
    WorldModelConfig,
    run_world_model_learning_loop,
)


@pytest.mark.parametrize(
    "malformed_observation",
    [
        pytest.param(jnp.zeros((2, 1), dtype=jnp.float32), id="column"),
        pytest.param(jnp.zeros((1, 2), dtype=jnp.float32), id="row"),
        pytest.param(jnp.zeros((1,), dtype=jnp.float32), id="short"),
    ],
)
def test_world_model_rejects_malformed_observation_vectors(
    malformed_observation: jax.Array,
) -> None:
    """Wrong-rank vectors must not be silently flattened through jitted APIs."""
    model = OneStepWorldModel(
        WorldModelConfig(observation_dim=2, n_actions=2, hidden_sizes=())
    )
    state = model.init(jr.key(10))
    observation = jnp.zeros((2,), dtype=jnp.float32)
    action = jnp.array(0, dtype=jnp.int32)
    reward = jnp.array(0.0, dtype=jnp.float32)

    calls = (
        lambda: model.input_features(malformed_observation, action),
        lambda: model.targets(malformed_observation, reward, observation),
        lambda: model.targets(observation, reward, malformed_observation),
        lambda: model.predict(state, malformed_observation, action),
        lambda: model.update(state, malformed_observation, action, reward, observation),
        lambda: model.update(state, observation, action, reward, malformed_observation),
    )
    for call in calls:
        with pytest.raises(ValueError, match=r"must have shape \(2,\)"):
            call()
        with pytest.raises(ValueError, match=r"must have shape \(2,\)"):
            jax.jit(call)()


@pytest.mark.parametrize("shape", [(1, 2), (2, 1)])
def test_world_model_rejects_malformed_continuous_actions(
    shape: tuple[int, int],
) -> None:
    model = OneStepWorldModel(
        WorldModelConfig(
            observation_dim=2,
            n_actions=None,
            action_dim=2,
            hidden_sizes=(),
        )
    )
    state = model.init(jr.key(11))
    observation = jnp.zeros((2,), dtype=jnp.float32)
    malformed_action = jnp.zeros(shape, dtype=jnp.float32)

    calls = (
        lambda: model.encode_action(malformed_action),
        lambda: model.input_features(observation, malformed_action),
        lambda: model.predict(state, observation, malformed_action),
        lambda: model.update(
            state,
            observation,
            malformed_action,
            jnp.array(0.0, dtype=jnp.float32),
            observation,
        ),
    )
    for call in calls:
        with pytest.raises(ValueError, match=r"action must have shape \(2,\)"):
            call()
        with pytest.raises(ValueError, match=r"action must have shape \(2,\)"):
            jax.jit(call)()


@pytest.mark.parametrize(
    ("operation", "field"),
    [
        ("encode_action", "action"),
        ("input_features", "action"),
        ("targets", "reward"),
        ("predict", "action"),
        ("update", "action"),
        ("update", "reward"),
    ],
)
def test_world_model_rejects_size_one_scalar_aliases(
    operation: str, field: str
) -> None:
    model = OneStepWorldModel(
        WorldModelConfig(
            observation_dim=2,
            n_actions=2,
            hidden_sizes=(),
            sparsity=0.0,
        )
    )
    state = model.init(jr.key(12))
    values = {
        "observation": jnp.zeros((2,), dtype=jnp.float32),
        "action": jnp.asarray(0, dtype=jnp.int32),
        "reward": jnp.asarray(0.5, dtype=jnp.float32),
        "next_observation": jnp.ones((2,), dtype=jnp.float32),
    }
    values[field] = jnp.ones((1,), dtype=jnp.float32)

    def call() -> object:
        if operation == "encode_action":
            return model.encode_action(values["action"])
        if operation == "input_features":
            return model.input_features(values["observation"], values["action"])
        if operation == "targets":
            return model.targets(
                values["observation"], values["reward"], values["next_observation"]
            )
        if operation == "predict":
            return model.predict(state, values["observation"], values["action"])
        return model.update(
            state,
            values["observation"],
            values["action"],
            values["reward"],
            values["next_observation"],
        )

    with pytest.raises(ValueError, match=field):
        call()
    with pytest.raises(ValueError, match=field):
        jax.jit(call)()


def test_world_model_preserves_wide_integer_action_identity() -> None:
    """A legal int32 action must not be rounded through float32 before encoding."""
    expected_action = 2**24 + 1
    model = OneStepWorldModel(
        WorldModelConfig(
            observation_dim=1,
            n_actions=expected_action + 1,
            hidden_sizes=(),
        )
    )
    action = jnp.asarray(expected_action, dtype=jnp.int32)

    @jax.jit
    def selected_entries(value: jax.Array) -> jax.Array:
        encoded = model.encode_action(value)
        # Consume only the two relevant entries so XLA can fuse away the
        # logically large one-hot vector required to expose the float32 cliff.
        return jnp.asarray([encoded[expected_action], encoded[expected_action - 1]])

    np.testing.assert_array_equal(selected_entries(action), [1.0, 0.0])


def test_world_model_preserves_direct_numeric_dtype_canonicalization() -> None:
    model = OneStepWorldModel(
        WorldModelConfig(
            observation_dim=2,
            n_actions=None,
            action_dim=2,
            hidden_sizes=(),
            sparsity=0.0,
        )
    )
    features = model.input_features(
        jnp.asarray([1, 2], dtype=jnp.int32),
        jnp.asarray([3, 4], dtype=jnp.int16),
    )
    targets = model.targets(
        jnp.asarray([1, 2], dtype=jnp.int32),
        jnp.asarray(1, dtype=jnp.int16),
        jnp.asarray([2, 3], dtype=jnp.int16),
    )
    assert features.dtype == jnp.float32
    assert targets.dtype == jnp.float32


@pytest.mark.parametrize(
    "field",
    ["observation", "action", "reward", "next_observation"],
)
def test_world_model_update_rejects_complex_operands(field: str) -> None:
    """A direct update must not discard imaginary transition components."""
    model = OneStepWorldModel(
        WorldModelConfig(
            observation_dim=2,
            n_actions=2,
            hidden_sizes=(),
            sparsity=0.0,
        )
    )
    state = model.init(jr.key(13))
    values = {
        "observation": jnp.zeros((2,), dtype=jnp.float32),
        "action": jnp.asarray(0, dtype=jnp.int32),
        "reward": jnp.asarray(0.5, dtype=jnp.float32),
        "next_observation": jnp.ones((2,), dtype=jnp.float32),
    }
    values[field] = jnp.full(
        values[field].shape,
        1.0 + 2.0j,
        dtype=jnp.complex64,
    )

    def call() -> object:
        return model.update(
            state,
            values["observation"],
            values["action"],
            values["reward"],
            values["next_observation"],
        )

    with pytest.raises(ValueError, match=rf"{field} must have a real numeric dtype"):
        call()
    with pytest.raises(ValueError, match=rf"{field} must have a real numeric dtype"):
        jax.jit(call)()


def test_world_model_update_is_finite_and_shape_stable() -> None:
    cfg = WorldModelConfig(
        observation_dim=3,
        n_actions=2,
        hidden_sizes=(),
        step_size=0.05,
        sparsity=0.0,
    )
    model = OneStepWorldModel(cfg)
    state = model.init(jr.key(0))

    obs = jnp.array([0.2, -0.1, 0.5], dtype=jnp.float32)
    action = jnp.array(1, dtype=jnp.int32)
    reward = jnp.array(0.75, dtype=jnp.float32)
    next_obs = jnp.array([0.3, -0.2, 0.9], dtype=jnp.float32)

    result = model.update(state, obs, action, reward, next_obs)

    chex.assert_shape(result.prediction.next_observation, (3,))
    chex.assert_shape(result.prediction.raw_predictions, (4,))
    chex.assert_shape(result.errors, (4,))
    chex.assert_shape(result.per_head_metrics, (4, 3))
    chex.assert_tree_all_finite(result.prediction.raw_predictions)
    chex.assert_tree_all_finite(result.reward_error)
    assert int(result.state.step_count) == 1


def test_world_model_update_retains_finite_wide_mse() -> None:
    observation_dim = 8
    model = OneStepWorldModel(
        WorldModelConfig(
            observation_dim=observation_dim,
            n_actions=2,
            hidden_sizes=(),
            step_size=0.0,
            sparsity=0.0,
        )
    )
    state = model.init(jr.key(20))
    heads = state.learner_state.head_params
    state = dataclasses.replace(
        state,
        learner_state=dataclasses.replace(
            state.learner_state,
            head_params=dataclasses.replace(
                heads,
                weights=tuple(jnp.zeros_like(weight) for weight in heads.weights),
                biases=tuple(
                    jnp.full_like(bias, 7e18)
                    if index > 0
                    else jnp.zeros_like(bias)
                    for index, bias in enumerate(heads.biases)
                ),
            ),
        ),
    )
    zeros = jnp.zeros((observation_dim,), dtype=jnp.float32)

    result = model.update(
        state,
        zeros,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0.0, dtype=jnp.float32),
        zeros,
    )

    assert bool(result.update_applied)
    assert bool(jnp.isfinite(result.observation_mse))
    assert float(result.observation_mse) == pytest.approx(4.9e37, rel=1e-6)
    assert int(result.state.step_count) == 1


def test_world_model_config_roundtrip_preserves_action_encoding() -> None:
    cfg = WorldModelConfig(
        observation_dim=5,
        n_actions=4,
        hidden_sizes=(8, 4),
        step_size=0.02,
        predict_delta=True,
    )
    model = OneStepWorldModel(cfg)
    restored = OneStepWorldModel.from_config(model.to_config())

    assert restored.config == cfg
    chex.assert_trees_all_close(
        restored.encode_action(jnp.array(2)),
        jnp.array([0.0, 0.0, 1.0, 0.0], dtype=jnp.float32),
    )


@pytest.mark.parametrize("tamper", ["missing_type", "wrong_type", "extra_field"])
def test_world_model_from_config_rejects_noncanonical_outer_schema(tamper: str) -> None:
    payload = OneStepWorldModel(
        WorldModelConfig(observation_dim=2, hidden_sizes=())
    ).to_config()
    if tamper == "missing_type":
        del payload["type"]
    elif tamper == "wrong_type":
        payload["type"] = "ActionConditionedWorldModel"
    else:
        payload["undeclared"] = None

    with pytest.raises(ValueError, match="fields|type"):
        OneStepWorldModel.from_config(payload)


def test_world_model_nan_targets_mask_missing_heads() -> None:
    cfg = WorldModelConfig(
        observation_dim=2,
        n_actions=2,
        hidden_sizes=(),
        step_size=0.1,
        sparsity=0.0,
    )
    model = OneStepWorldModel(cfg)
    state = model.init(jr.key(1))

    result = model.update(
        state,
        jnp.array([1.0, 0.0], dtype=jnp.float32),
        jnp.array(0, dtype=jnp.int32),
        jnp.array(jnp.nan, dtype=jnp.float32),
        jnp.array([0.5, jnp.nan], dtype=jnp.float32),
    )

    assert bool(jnp.isnan(result.per_head_metrics[0, 0]))
    assert bool(jnp.isfinite(result.per_head_metrics[1, 0]))
    assert bool(jnp.isnan(result.per_head_metrics[2, 0]))


def test_world_model_scan_is_jit_compatible() -> None:
    cfg = WorldModelConfig(
        observation_dim=2,
        n_actions=2,
        hidden_sizes=(),
        step_size=0.05,
        sparsity=0.0,
    )
    model = OneStepWorldModel(cfg)
    state = model.init(jr.key(2))
    observations = jnp.array(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        dtype=jnp.float32,
    )
    actions = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
    rewards = actions.astype(jnp.float32)
    next_observations = observations + rewards[:, None]

    result = jax.jit(
        lambda s: run_world_model_learning_loop(
            model,
            s,
            observations,
            actions,
            rewards,
            next_observations,
        )
    )(state)

    chex.assert_shape(result.reward_predictions, (4,))
    chex.assert_shape(result.next_observation_predictions, (4, 2))
    chex.assert_tree_all_finite(result.reward_predictions)
    chex.assert_tree_all_finite(result.next_observation_predictions)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_world_model_scan_rejects_wide_host_integer_action(dtype) -> None:
    """Host integers outside int32 cannot wrap onto a legal scan action."""
    model = OneStepWorldModel(
        WorldModelConfig(
            observation_dim=1,
            n_actions=2,
            hidden_sizes=(),
            sparsity=0.0,
        )
    )
    observations = jnp.zeros((1, 1), dtype=jnp.float32)
    result = run_world_model_learning_loop(
        model,
        model.init(jr.key(0)),
        observations,
        np.asarray([2**32], dtype=dtype),
        jnp.zeros((1,), dtype=jnp.float32),
        observations,
    )

    assert not bool(result.updates_applied[0])
    assert int(result.state.step_count) == 0


def test_world_model_learns_action_conditional_deterministic_transition() -> None:
    cfg = WorldModelConfig(
        observation_dim=2,
        n_actions=2,
        hidden_sizes=(),
        step_size=0.08,
        sparsity=0.0,
    )
    model = OneStepWorldModel(cfg)
    state = model.init(jr.key(3))

    base = jnp.tile(
        jnp.array(
            [[0.0, 0.0], [1.0, -1.0], [-0.5, 0.5], [0.25, -0.75]],
            dtype=jnp.float32,
        ),
        (160, 1),
    )
    actions = jnp.arange(base.shape[0], dtype=jnp.int32) % 2
    action_f = actions.astype(jnp.float32)
    rewards = 0.25 + 0.5 * action_f + 0.1 * base[:, 0]
    next_observations = jnp.stack(
        [
            base[:, 0] + action_f,
            base[:, 1] - 0.5 * action_f,
        ],
        axis=1,
    )

    result = run_world_model_learning_loop(
        model,
        state,
        base,
        actions,
        rewards,
        next_observations,
    )
    result.reward_errors.block_until_ready()
    first_mse = jnp.nanmean(result.per_head_metrics[:32, :, 0])
    last_mse = jnp.nanmean(result.per_head_metrics[-32:, :, 0])

    pred_a0 = model.predict(
        result.state,
        jnp.array([0.0, 0.0], dtype=jnp.float32),
        jnp.array(0, dtype=jnp.int32),
    )
    pred_a1 = model.predict(
        result.state,
        jnp.array([0.0, 0.0], dtype=jnp.float32),
        jnp.array(1, dtype=jnp.int32),
    )

    assert float(last_mse) < float(first_mse)
    assert float(pred_a1.reward - pred_a0.reward) > 0.25
    assert float(pred_a1.next_observation[0] - pred_a0.next_observation[0]) > 0.5


def test_world_model_config_validates_all_public_fields_and_resources() -> None:
    config = WorldModelConfig(
        observation_dim=np.int32(3),
        n_actions=np.uint8(2),
        action_dim=np.int64(1),
        hidden_sizes=(np.uint16(4),),
        step_size=np.float64(0.02),
    )
    assert type(config.observation_dim) is int
    assert type(config.n_actions) is int
    assert type(config.action_dim) is int
    assert config.hidden_sizes == (4,)
    assert type(config.step_size) is float

    invalid = (
        {"observation_dim": True},
        {"n_actions": 2.5},
        {"action_dim": False},
        {"hidden_sizes": [4]},
        {"step_size": -0.01},
        {"sparsity": float("nan")},
        {"leaky_relu_slope": 1.1},
        {"use_layer_norm": np.bool_(True)},
        {"predict_delta": 1},
    )
    for overrides in invalid:
        with pytest.raises(ValueError):
            WorldModelConfig(**{"observation_dim": 2, **overrides})  # type: ignore[arg-type]

    assert WorldModelConfig(observation_dim=2, step_size=0.0).step_size == 0.0
    with pytest.raises(ValueError, match="remain positive once narrowed.*or be exact zero"):
        WorldModelConfig(observation_dim=2, step_size=1e-100)

    with pytest.raises(ValueError, match="combined_direct_state_bytes"):
        WorldModelConfig(observation_dim=20_000, n_actions=2, hidden_sizes=())


def test_world_model_config_deserialization_preserves_sequence_compatibility() -> None:
    payload = WorldModelConfig(observation_dim=2, hidden_sizes=()).to_config()
    assert WorldModelConfig.from_config(payload).hidden_sizes == ()
    payload["hidden_sizes"] = (3,)
    assert WorldModelConfig.from_config(payload).hidden_sizes == (3,)
    payload["hidden_sizes"] = range(2)
    with pytest.raises(ValueError, match="actual list or tuple"):
        WorldModelConfig.from_config(payload)


def test_world_model_scan_preflights_metadata_and_complete_result_resources() -> None:
    model = OneStepWorldModel(WorldModelConfig(observation_dim=1, hidden_sizes=()))
    state = model.init(jr.key(0))
    with pytest.raises(ValueError, match="rewards must have shape"):
        run_world_model_learning_loop(
            model,
            state,
            jnp.zeros((2, 1), dtype=jnp.float32),
            jnp.zeros((2,), dtype=jnp.int32),
            jnp.zeros((2, 1), dtype=jnp.float32),
            jnp.zeros((2, 1), dtype=jnp.float32),
        )
    with pytest.raises(ValueError, match="real numeric dtype"):
        run_world_model_learning_loop(
            model,
            state,
            jnp.zeros((2, 1), dtype=jnp.float32),
            jnp.zeros((2,), dtype=jnp.int32),
            jnp.zeros((2,), dtype=jnp.complex64),
            jnp.zeros((2, 1), dtype=jnp.float32),
        )

    steps = 60_000_000
    with pytest.raises(ValueError, match="byte count"):
        run_world_model_learning_loop(
            model,
            state,
            jax.ShapeDtypeStruct((steps, 1), jnp.float32),
            jax.ShapeDtypeStruct((steps,), jnp.int32),
            jax.ShapeDtypeStruct((steps,), jnp.float32),
            jax.ShapeDtypeStruct((steps, 1), jnp.float32),
        )


def test_world_model_outer_step_count_saturates() -> None:
    model = OneStepWorldModel(
        WorldModelConfig(observation_dim=1, n_actions=2, hidden_sizes=(), sparsity=0.0)
    )
    state = dataclasses.replace(
        model.init(jr.key(0)), step_count=jnp.asarray(2**31 - 1, dtype=jnp.int32)
    )
    result = model.update(
        state,
        jnp.asarray([0.0], dtype=jnp.float32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray([0.0], dtype=jnp.float32),
    )
    assert bool(result.update_applied)
    assert int(result.state.step_count) == 2**31 - 1


def test_world_model_config_rejects_hostile_float_subclass_without_hooks() -> None:
    hook_ran = False

    class HostileFloat(float):
        def as_integer_ratio(self) -> tuple[int, int]:
            nonlocal hook_ran
            hook_ran = True
            raise AssertionError("untrusted ratio hook ran")

    with pytest.raises(ValueError, match="finite real scalar"):
        WorldModelConfig(observation_dim=2, step_size=HostileFloat(0.1))
    assert not hook_ran



def test_world_model_scan_preserves_initialized_host_clocks() -> None:
    model = OneStepWorldModel(
        WorldModelConfig(observation_dim=2, n_actions=2, hidden_sizes=())
    )
    initial = model.init(jr.key(17))
    observations = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    actions = jnp.array([0, 1], dtype=jnp.int32)
    rewards = jnp.array([0.5, -0.25], dtype=jnp.float32)
    result = run_world_model_learning_loop(
        model, initial, observations, actions, rewards, observations[::-1]
    )
    continued = run_world_model_learning_loop(
        model, result.state, observations, actions, rewards, observations[::-1]
    )
    for returned in (result.state, continued.state):
        assert type(returned.learner_state.birth_timestamp) is float
        assert returned.learner_state.birth_timestamp == initial.learner_state.birth_timestamp
        assert type(returned.learner_state.uptime_s) is float
        assert returned.learner_state.uptime_s == initial.learner_state.uptime_s
    assert int(continued.state.step_count) == 4


def test_world_model_single_step_update_preserves_exact_host_clocks() -> None:
    """Single-step update must keep Python-float host clocks, like the scan paths.

    ``1700000000.125`` and ``2**24 + 0.25`` are not representable in float32,
    so a traced-through update would silently narrow the learner clocks
    (birth to 1.7e9, uptime to 16777216.0).
    """
    model = OneStepWorldModel(
        WorldModelConfig(observation_dim=2, n_actions=2, hidden_sizes=())
    )
    initial = model.init(jr.key(17))
    state = dataclasses.replace(
        initial,
        learner_state=dataclasses.replace(
            initial.learner_state,
            birth_timestamp=1700000000.125,
            uptime_s=2**24 + 0.25,
        ),
    )
    obs = jnp.zeros((2,), dtype=jnp.float32)
    result = model.update(
        state, obs, jnp.array(0, dtype=jnp.int32), jnp.array(0.0, dtype=jnp.float32), obs
    )
    assert bool(result.update_applied)
    assert int(result.state.step_count) == 1
    assert type(result.state.learner_state.birth_timestamp) is float
    assert result.state.learner_state.birth_timestamp == 1700000000.125
    assert type(result.state.learner_state.uptime_s) is float
    assert result.state.learner_state.uptime_s == 2**24 + 0.25
    assert type(result.learner_result.state.birth_timestamp) is float
    assert result.learner_result.state.birth_timestamp == 1700000000.125
    assert type(result.learner_result.state.uptime_s) is float
    assert result.learner_result.state.uptime_s == 2**24 + 0.25


@pytest.mark.parametrize("compiled", [False, True])
def test_discrete_world_models_reject_boolean_actions(compiled: bool) -> None:
    """A boolean is not an action code; JAX would silently read True as action 1."""
    one_step = OneStepWorldModel(
        WorldModelConfig(observation_dim=2, n_actions=2, hidden_sizes=())
    )
    conditioned = ActionConditionedWorldModel(
        ActionConditionedWorldModelConfig(observation_dim=2, n_actions=2, hidden_sizes=())
    )
    action = jnp.array(True)

    for model in (one_step, conditioned):
        encode = jax.jit(model.encode_action) if compiled else model.encode_action
        with pytest.raises(ValueError, match="action must have a real numeric dtype"):
            encode(action)
        with pytest.raises(ValueError, match="action must have a real numeric dtype"):
            encode(True)  # type: ignore[arg-type]


def test_discrete_world_model_update_rejects_boolean_action_before_learning() -> None:
    model = ActionConditionedWorldModel(
        ActionConditionedWorldModelConfig(observation_dim=2, n_actions=2, hidden_sizes=())
    )
    state = model.init(jr.key(0))
    zero = jnp.zeros(2, dtype=jnp.float32)

    with pytest.raises(ValueError, match="action must have a real numeric dtype"):
        model.update(state, zero, jnp.array(False), jnp.array(0.0), jnp.array(1.0), zero)


def test_one_step_world_model_fails_visible_and_rejects_nonfinite_observation() -> None:
    """Invalid observation or action must keep public features/predictions NaN and reject update."""
    model = OneStepWorldModel(
        WorldModelConfig(
            observation_dim=2,
            n_actions=2,
            hidden_sizes=(2,),
            leaky_relu_slope=0.0,
            use_layer_norm=False,
            predict_delta=False,
            sparsity=0.0,
        )
    )
    state = model.init(jr.key(21))
    trunk = state.learner_state.trunk_params
    neg_trunk = dataclasses.replace(
        trunk,
        weights=(-jnp.ones_like(trunk.weights[0]),),
        biases=(jnp.zeros_like(trunk.biases[0]),),
    )
    state = dataclasses.replace(
        state,
        learner_state=dataclasses.replace(state.learner_state, trunk_params=neg_trunk),
    )

    inf_obs = jnp.array([jnp.inf, 1.0], dtype=jnp.float32)
    valid_obs = jnp.array([0.5, 1.0], dtype=jnp.float32)
    assert bool(jnp.all(jnp.isnan(model.input_features(inf_obs, jnp.int32(0)))))
    assert bool(jnp.all(jnp.isnan(model.input_features(valid_obs, jnp.int32(5)))))

    for bad_obs, bad_act in ((inf_obs, jnp.int32(0)), (valid_obs, jnp.int32(5))):
        pred = model.predict(state, bad_obs, bad_act)
        assert bool(jnp.all(jnp.isnan(pred.next_observation)))
        assert bool(jnp.isnan(pred.reward))
        assert bool(jnp.all(jnp.isnan(pred.raw_predictions)))

    res = model.update(
        state,
        inf_obs,
        jnp.int32(0),
        jnp.float32(1.0),
        valid_obs,
    )
    assert not bool(res.update_applied)
    assert int(res.state.step_count) == 0


def test_world_model_update_preflights_working_set_without_init() -> None:
    """Calling update directly without init must still enforce the working-set budget."""
    wm = OneStepWorldModel(
        WorldModelConfig(observation_dim=11_582, n_actions=2, hidden_sizes=())
    )
    small_state = OneStepWorldModel(
        WorldModelConfig(observation_dim=1, n_actions=2, hidden_sizes=())
    ).init(jr.key(0))
    obs = jnp.zeros((11_582,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="update working set byte count"):
        wm.update(small_state, obs, jnp.int32(0), jnp.float32(0.0), obs)
