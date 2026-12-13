"""Tests for STOMP checkpoint payloads and state migration (core/options.py)."""

import dataclasses
from collections.abc import Iterator, Mapping
from types import MappingProxyType

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from alberta_framework.core.options import (
    DISPATCH_OWNER_BASE_PRIMITIVE,
    STOMP_OPTION_MODEL_EXPANSION_FIELDS,
    STOMP_STATE_EXPANSION_FIELDS,
    STOMP_STATE_LIFETIME_FIELDS,
    IntraOptionPoliciesState,
    OptionModelsState,
    STOMPAgent,
    STOMPConfig,
    STOMPSpecArrays,
    STOMPState,
    SubtaskSpec,
    _differential_q_update,
    _differential_semidp_q_update,
    _stomp_direct_array_scalars,
    _update_intra_option_policy,
    load_stomp_state_with_migration,
    replace_dispatched_primitive_action,
    stomp_state_to_checkpoint_payload,
)

OBS_DIM = 3
N_PRIMITIVE = 2
N_OPTIONS = 2


@pytest.mark.unit
class TestSubtaskSpecValidation:
    """SubtaskSpec must reject non-finite thresholds and degenerate scales."""

    def test_valid_spec_accepted(self) -> None:
        spec = SubtaskSpec(feature_index=0, threshold=0.5, pseudo_reward_scale=2.0)
        assert spec.threshold == 0.5
        assert spec.pseudo_reward_scale == 2.0

    @pytest.mark.parametrize("threshold", [float("nan"), float("inf"), 0.0, -1.0])
    def test_rejects_bad_threshold(self, threshold: float) -> None:
        with pytest.raises(ValueError, match="threshold"):
            SubtaskSpec(feature_index=0, threshold=threshold)

    @pytest.mark.parametrize("scale", [float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
    def test_rejects_bad_pseudo_reward_scale(self, scale: float) -> None:
        with pytest.raises(ValueError, match="pseudo_reward_scale"):
            SubtaskSpec(feature_index=0, pseudo_reward_scale=scale)



@pytest.mark.parametrize(
    "field",
    [
        "base_step_size",
        "base_avg_reward_step_size",
        "base_trace_decay",
        "option_step_size",
        "option_avg_reward_step_size",
        "option_trace_decay",
        "option_gamma",
        "option_model_decay",
        "option_model_step_size",
        "epsilon_base",
        "epsilon_option",
        "option_target_epsilon",
    ],
)
def test_stomp_config_rejects_scalars_that_narrow_to_float32_zero(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        STOMPConfig(**{field: 2.0**-150})  # type: ignore[arg-type]

    smallest_subnormal = 2.0**-149
    assert getattr(STOMPConfig(**{field: 0.0}), field) == 0.0  # type: ignore[arg-type]
    cfg = STOMPConfig(**{field: smallest_subnormal})  # type: ignore[arg-type]
    assert getattr(cfg, field) == smallest_subnormal

def _agent() -> STOMPAgent:
    return STOMPAgent(
        STOMPConfig(
            subtask_specs=(
                SubtaskSpec(feature_index=0),
                SubtaskSpec(feature_index=1),
            ),
            observation_dim=OBS_DIM,
            n_primitive_actions=N_PRIMITIVE,
        )
    )


def _state() -> STOMPState:
    agent = _agent()
    state = agent.init(jr.key(0))
    return agent.start(state, jnp.array([0.5, -0.25, 1.0], dtype=jnp.float32))


def _old_format_payload(state: STOMPState) -> dict:
    """Synthesize a pre-expansion checkpoint payload from a current state."""
    payload = stomp_state_to_checkpoint_payload(state)
    for name in STOMP_STATE_EXPANSION_FIELDS:
        del payload[name]
    for name in STOMP_STATE_LIFETIME_FIELDS:
        del payload[name]
    for name in STOMP_OPTION_MODEL_EXPANSION_FIELDS:
        del payload["option_models"][name]
    return payload


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_stomp_start_rejects_nonfinite_observation(bad_value: float) -> None:
    agent = _agent()
    source = agent.init(jr.key(17))
    observation = jnp.asarray((bad_value, 0.25, -0.5), dtype=jnp.float32)

    with pytest.raises(ValueError, match="initial_observation must contain only finite values"):
        agent.start(source, observation)

    valid_observation = jnp.asarray((0.5, -0.25, 1.0), dtype=jnp.float32)
    valid_started = agent.start(source, valid_observation)
    result = agent.update(
        valid_started,
        jnp.asarray(0.75, dtype=jnp.float32),
        jnp.asarray((-0.1, 0.4, 0.8), dtype=jnp.float32),
        jnp.asarray(0.9, dtype=jnp.float32),
    )
    assert bool(result.update_applied)
    assert bool(agent.state_valid(result.state))

    traced_started = jax.jit(agent.start)(source, valid_observation)
    chex.assert_trees_all_equal(traced_started.base_last_obs, valid_observation)
    assert bool(agent.state_valid(traced_started))


def test_stomp_start_allows_concrete_observation_captured_by_trace() -> None:
    agent = _agent()
    source = agent.init(jr.key(19))
    valid_observation = jnp.asarray((0.5, -0.25, 1.0), dtype=jnp.float32)

    nested_traced_started = jax.jit(
        lambda current: jax.lax.cond(
            jnp.asarray(True),
            lambda selected: agent.start(selected, valid_observation),
            lambda selected: selected,
            current,
        )
    )(source)
    chex.assert_trees_all_equal(nested_traced_started.base_last_obs, valid_observation)
    assert bool(agent.state_valid(nested_traced_started))


class TestStompCheckpointRoundTrip:
    """Current-format payloads must round-trip losslessly."""

    def test_new_format_round_trips(self) -> None:
        state = _state()

        restored = load_stomp_state_with_migration(stomp_state_to_checkpoint_payload(state))

        chex.assert_trees_all_equal(restored, state)

    def test_migrated_state_round_trips(self) -> None:
        state = _state()
        migrated = load_stomp_state_with_migration(_old_format_payload(state))

        restored = load_stomp_state_with_migration(stomp_state_to_checkpoint_payload(migrated))

        chex.assert_trees_all_equal(restored, migrated)


class TestStompStateMigration:
    """Pre-expansion payloads gain zero-filled expansion fields."""

    def test_old_format_fills_option_model_zeros(self) -> None:
        state = _state()

        migrated = load_stomp_state_with_migration(_old_format_payload(state))

        for name in STOMP_OPTION_MODEL_EXPANSION_FIELDS:
            value = getattr(migrated.option_models, name)
            chex.assert_shape(value, (N_OPTIONS,))
            assert value.dtype == jnp.float32
            assert bool(jnp.all(value == 0.0))

    def test_old_format_fills_scalar_accumulator_zeros(self) -> None:
        state = _state()

        migrated = load_stomp_state_with_migration(_old_format_payload(state))

        for name in STOMP_STATE_EXPANSION_FIELDS:
            value = getattr(migrated, name)
            chex.assert_shape(value, ())
            assert value.dtype == jnp.float32
            assert float(value) == 0.0

    def test_old_format_preserves_shared_fields(self) -> None:
        state = _state()

        migrated = load_stomp_state_with_migration(_old_format_payload(state))

        chex.assert_trees_all_equal(migrated.base_learner_state, state.base_learner_state)
        chex.assert_trees_all_equal(migrated.option_policies, state.option_policies)
        chex.assert_trees_all_equal(
            migrated.option_models.cumreward_ema, state.option_models.cumreward_ema
        )
        chex.assert_trees_all_equal(
            migrated.option_models.discount_ema, state.option_models.discount_ema
        )
        chex.assert_trees_all_equal(migrated.step_count, state.step_count)
        chex.assert_trees_all_equal(migrated.executing_option, state.executing_option)

    def test_migrated_state_matches_fresh_init_priors(self) -> None:
        """Filled defaults equal a fresh agent's expansion-field priors."""
        agent = _agent()
        fresh = agent.init(jr.key(1))
        migrated = load_stomp_state_with_migration(_old_format_payload(_state()))

        for name in STOMP_OPTION_MODEL_EXPANSION_FIELDS:
            chex.assert_trees_all_equal(
                getattr(migrated.option_models, name),
                getattr(fresh.option_models, name),
            )


class TestStompMigrationFailsClosed:
    """Anything other than the two known templates must be rejected."""

    def test_missing_required_state_field_raises(self) -> None:
        payload = stomp_state_to_checkpoint_payload(_state())
        del payload["base_average_reward"]

        with pytest.raises(ValueError, match="base_average_reward"):
            load_stomp_state_with_migration(payload)

    def test_missing_required_option_model_field_raises(self) -> None:
        payload = stomp_state_to_checkpoint_payload(_state())
        del payload["option_models"]["cumreward_ema"]

        with pytest.raises(ValueError, match="cumreward_ema"):
            load_stomp_state_with_migration(payload)

    def test_unknown_state_field_raises(self) -> None:
        payload = stomp_state_to_checkpoint_payload(_state())
        payload["not_a_field"] = jnp.array(0.0, dtype=jnp.float32)

        with pytest.raises(ValueError, match="not_a_field"):
            load_stomp_state_with_migration(payload)

    def test_unknown_option_model_field_raises(self) -> None:
        payload = stomp_state_to_checkpoint_payload(_state())
        payload["option_models"]["not_a_field"] = jnp.zeros(N_OPTIONS, dtype=jnp.float32)

        with pytest.raises(ValueError, match="not_a_field"):
            load_stomp_state_with_migration(payload)

    def test_incomplete_option_policies_raises(self) -> None:
        payload = stomp_state_to_checkpoint_payload(_state())
        del payload["option_policies"]["traces"]

        with pytest.raises(ValueError, match="option-policy"):
            load_stomp_state_with_migration(payload)

    def test_non_mapping_option_models_raises(self) -> None:
        payload = stomp_state_to_checkpoint_payload(_state())
        payload["option_models"] = 3.0

        with pytest.raises(ValueError, match="option_models"):
            load_stomp_state_with_migration(payload)


def test_primitive_only_stomp_has_typed_empty_option_state_and_base_only_updates() -> None:
    specs = STOMPSpecArrays.from_specs([])
    chex.assert_shape(specs.feature_indices, (0,))
    chex.assert_shape(specs.thresholds, (0,))
    chex.assert_shape(specs.pseudo_reward_scales, (0,))
    chex.assert_shape(specs.max_option_steps, (0,))
    assert specs.feature_indices.dtype == jnp.int32
    assert specs.thresholds.dtype == jnp.float32
    assert specs.pseudo_reward_scales.dtype == jnp.float32
    assert specs.max_option_steps.dtype == jnp.int32
    assert specs.to_list() == []

    config = STOMPConfig(
        subtask_specs=(),
        observation_dim=OBS_DIM,
        n_primitive_actions=N_PRIMITIVE,
        epsilon_base=0.0,
        option_planning_backups_per_step=0,
    )
    agent = STOMPAgent(config)
    state = agent.init(jr.key(44))
    chex.assert_shape(state.option_policies.q_weights, (0, N_PRIMITIVE, OBS_DIM))
    chex.assert_shape(state.option_models.next_state_weights, (0, OBS_DIM, OBS_DIM))
    assert bool(agent.state_valid(state))

    observation = jnp.asarray((0.25, -0.5, 1.0), dtype=jnp.float32)
    started = agent.start(state, observation)
    assert int(started.executing_option) == -1
    assert int(started.base_last_action) == int(started.last_primitive_action)
    assert 0 <= int(started.last_primitive_action) < N_PRIMITIVE
    assert bool(agent.state_valid(started))
    masked_start = agent.start_with_extended_action_mask(
        state,
        observation,
        jnp.ones((N_PRIMITIVE,), dtype=jnp.bool_),
    )
    chex.assert_trees_all_equal(masked_start.state, started)
    chex.assert_trees_all_equal(masked_start.primitive_action, started.last_primitive_action)

    restored = load_stomp_state_with_migration(stomp_state_to_checkpoint_payload(started))
    chex.assert_trees_all_equal(restored, started)

    result = agent.update(
        started,
        jnp.asarray(0.75, dtype=jnp.float32),
        jnp.asarray((-0.1, 0.4, 0.8), dtype=jnp.float32),
        jnp.asarray(0.9, dtype=jnp.float32),
    )
    assert bool(result.update_applied)
    assert int(result.executing_option) == -1
    assert not bool(result.option_terminated)
    assert float(result.pseudo_reward) == 0.0
    assert float(result.option_importance_ratio) == 0.0
    assert int(result.planning_backups) == 0
    assert int(result.nested_updates_required) == 1
    assert int(result.nested_updates_applied) == 1
    assert bool(agent.state_valid(result.state))

    replacement = replace_dispatched_primitive_action(
        result.state,
        result.state.base_last_obs,
        jnp.asarray(1 - int(result.primitive_action), dtype=jnp.int32),
    )
    assert bool(replacement.decision.applied)
    assert int(replacement.decision.owner) == DISPATCH_OWNER_BASE_PRIMITIVE
    assert int(replacement.state.executing_option) == -1

    with pytest.raises(ValueError, match="primitive-only STOMP"):
        STOMPConfig(
            subtask_specs=(),
            observation_dim=OBS_DIM,
            n_primitive_actions=N_PRIMITIVE,
            option_planning_backups_per_step=1,
        )


def test_differential_q_infinite_reward_does_not_poison_weights() -> None:
    """Inf reward is 0*inf = NaN on silent features and unused actions."""
    n_actions, dim = 2, 2
    q = jnp.zeros((n_actions, dim), dtype=jnp.float32)
    z = jnp.zeros((n_actions, dim), dtype=jnp.float32)
    rbar = jnp.array(0.0, dtype=jnp.float32)
    obs = jnp.array([0.0, 1.0], dtype=jnp.float32)
    action = jnp.int32(0)
    nxt = jnp.array([0.0, 1.0], dtype=jnp.float32)
    kw = dict(step_size=0.1, avg_reward_step_size=0.01, trace_decay=0.0, n_actions=n_actions)

    new_q, new_z, new_rbar, td_error, update_applied = _differential_q_update(
        q, z, rbar, obs, action, jnp.array(jnp.inf, dtype=jnp.float32), nxt, **kw
    )
    chex.assert_trees_all_close(new_q, q)
    chex.assert_trees_all_close(new_z, z)
    chex.assert_trees_all_close(new_rbar, rbar)
    assert float(td_error) == 0.0
    assert not bool(update_applied)

    recovered_q, _, recovered_rbar, _, recovered_applied = _differential_q_update(
        new_q, new_z, new_rbar, obs, action, jnp.array(1.0, dtype=jnp.float32), nxt, **kw
    )
    chex.assert_tree_all_finite(recovered_q)
    chex.assert_tree_all_finite(recovered_rbar)
    assert bool(recovered_applied)


def test_semidp_q_infinite_reward_does_not_poison_weights() -> None:
    n_actions, dim = 2, 2
    q = jnp.zeros((n_actions, dim), dtype=jnp.float32)
    z = jnp.zeros((n_actions, dim), dtype=jnp.float32)
    rbar = jnp.array(0.0, dtype=jnp.float32)
    obs = jnp.array([0.0, 1.0], dtype=jnp.float32)
    action = jnp.int32(0)
    nxt = jnp.array([0.0, 1.0], dtype=jnp.float32)
    kw = dict(
        step_size=0.1,
        avg_reward_step_size=0.01,
        trace_decay=0.0,
        n_actions=n_actions,
        baseline_mass=jnp.array(1.0, dtype=jnp.float32),
        discount=jnp.array(1.0, dtype=jnp.float32),
    )

    new_q, new_z, new_rbar, td_error, update_applied = _differential_semidp_q_update(
        q, z, rbar, obs, action, jnp.array(jnp.inf, dtype=jnp.float32), nxt, **kw
    )
    chex.assert_trees_all_close(new_q, q)
    chex.assert_trees_all_close(new_z, z)
    chex.assert_trees_all_close(new_rbar, rbar)
    assert float(td_error) == 0.0
    assert not bool(update_applied)


def _differential_family_step(
    *,
    q_value: np.float32,
    reward: np.float32,
    average_reward: np.float32,
    next_feature: np.float32,
    step_size: float,
    compile: bool,
) -> dict[str, tuple[object, object, object, object, object]]:
    """Run the three differential Q updates on one shared scalar transition."""
    n_actions = 1
    q = jnp.asarray([[q_value]], dtype=jnp.float32)
    traces = jnp.zeros((n_actions, 1), dtype=jnp.float32)
    rbar = jnp.asarray(average_reward, dtype=jnp.float32)
    obs = jnp.ones((1,), dtype=jnp.float32)
    action = jnp.int32(0)
    nxt = jnp.asarray([next_feature], dtype=jnp.float32)
    reward_arr = jnp.asarray(reward, dtype=jnp.float32)
    common = dict(step_size=step_size, avg_reward_step_size=0.0, trace_decay=0.0)
    differential = _differential_q_update
    semidp = _differential_semidp_q_update
    intra = _update_intra_option_policy
    if compile:
        static = ("step_size", "avg_reward_step_size", "trace_decay")
        differential = jax.jit(differential, static_argnames=(*static, "n_actions"))
        semidp = jax.jit(semidp, static_argnames=(*static, "n_actions"))
        intra = jax.jit(intra, static_argnames=(*static, "n_primitive_actions"))
    diff_q, diff_z, diff_r, diff_td, diff_applied = differential(
        q,
        traces,
        rbar,
        obs,
        action,
        reward_arr,
        nxt,
        n_actions=n_actions,
        **common,
    )
    semi_q, semi_z, semi_r, semi_td, semi_applied = semidp(
        q,
        traces,
        rbar,
        obs,
        action,
        reward_arr,
        nxt,
        n_actions=n_actions,
        baseline_mass=jnp.asarray(1.0, dtype=jnp.float32),
        discount=jnp.asarray(1.0, dtype=jnp.float32),
        **common,
    )
    policies = IntraOptionPoliciesState(
        q_weights=q[None, ...],
        traces=traces[None, ...],
        average_rewards=rbar[None],
        previous_discounts=jnp.ones((1,), dtype=jnp.float32),
    )
    new_policies, intra_td, intra_applied = intra(
        policies,
        jnp.int32(0),
        obs,
        action,
        reward_arr,
        nxt,
        jnp.asarray(False),
        jnp.asarray(1.0, dtype=jnp.float32),
        n_primitive_actions=n_actions,
        importance_ratio=jnp.asarray(1.0, dtype=jnp.float32),
        **common,
    )
    return {
        "differential": (diff_q, diff_z, diff_r, diff_td, diff_applied),
        "semidp": (semi_q, semi_z, semi_r, semi_td, semi_applied),
        "intra": (
            new_policies.q_weights[0],
            new_policies.traces[0],
            new_policies.average_rewards[0],
            intra_td,
            intra_applied,
        ),
    }


def _assert_differential_family(
    *,
    q_value: np.float32,
    reward: np.float32,
    average_reward: np.float32,
    next_feature: np.float32,
    step_size: float,
    expected_applied: bool,
    expected_td: np.float32,
    expected_weight: np.float32,
) -> None:
    shown_weight = expected_weight if expected_applied else q_value
    expected_q = np.asarray([[shown_weight]], dtype=np.float32)
    expected_rbar = np.asarray(average_reward, dtype=np.float32)
    if expected_applied:
        expected_traces = np.ones((1, 1), dtype=np.float32)
    else:
        expected_traces = np.zeros((1, 1), dtype=np.float32)
    for compile in (False, True):
        if compile:
            outcome = _differential_family_step(
                q_value=q_value,
                reward=reward,
                average_reward=average_reward,
                next_feature=next_feature,
                step_size=step_size,
                compile=True,
            )
        else:
            with jax.disable_jit():
                outcome = _differential_family_step(
                    q_value=q_value,
                    reward=reward,
                    average_reward=average_reward,
                    next_feature=next_feature,
                    step_size=step_size,
                    compile=False,
                )
        for name, (new_q, new_z, new_rbar, td, applied) in outcome.items():
            assert bool(applied) is expected_applied, name
            np.testing.assert_array_equal(np.asarray(td), expected_td, err_msg=name)
            np.testing.assert_array_equal(np.asarray(new_q), expected_q, err_msg=name)
            np.testing.assert_array_equal(np.asarray(new_z), expected_traces, err_msg=name)
            np.testing.assert_array_equal(np.asarray(new_rbar), expected_rbar, err_msg=name)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_overflowing_differential_sum_keeps_finite_cancelled_td(sign: float) -> None:
    """``R - rbar + Q(s', ·)`` overflows; cancelling it against Q(s, a) does not.

    Matching reward, Q(s, a), and max Q(s', ·) at ``sign * 2e38`` with a zero
    baseline leaves a TD error of that magnitude. A fresh trace then steps the
    weight by ``alpha`` times the same magnitude.
    """
    magnitude = np.float32(sign * 2.0e38)
    alpha = np.float32(0.1)
    _assert_differential_family(
        q_value=magnitude,
        reward=magnitude,
        average_reward=np.float32(0.0),
        next_feature=np.float32(1.0),
        step_size=0.1,
        expected_applied=True,
        expected_td=magnitude,
        expected_weight=np.float32(magnitude + alpha * magnitude),
    )


def test_finite_differential_sum_keeps_left_to_right_rounding() -> None:
    """A finite partial sum keeps ``((R - rbar) + Q') - Q``, even when reordering differs."""
    reward = np.float32(0.1)
    baseline = np.float32(0.2)
    bootstrap = np.float32(1.0e10)
    prediction = np.float32(1.0e10)
    expected_td = np.float32((reward - baseline) + bootstrap - prediction)
    alpha = np.float32(0.1)
    _assert_differential_family(
        q_value=prediction,
        reward=reward,
        average_reward=baseline,
        next_feature=np.float32(1.0),
        step_size=0.1,
        expected_applied=True,
        expected_td=expected_td,
        expected_weight=np.float32(prediction + alpha * expected_td),
    )


@pytest.mark.parametrize(
    ("next_feature", "step_size"),
    [(0.0, 0.1), (1.0, 1.0)],
)
def test_unrepresentable_differential_update_still_rejects(
    next_feature: float,
    step_size: float,
) -> None:
    """Reject a TD error or weight step that is still outside float32."""
    magnitude = np.float32(2.0e38)
    weight = np.float32(-magnitude if next_feature == 0.0 else magnitude)
    _assert_differential_family(
        q_value=weight,
        reward=magnitude,
        average_reward=np.float32(0.0),
        next_feature=np.float32(next_feature),
        step_size=step_size,
        expected_applied=False,
        expected_td=np.float32(0.0),
        expected_weight=weight,
    )


def _cancelled_target_state(agent: STOMPAgent, *, next_q_value: float) -> STOMPState:
    """Start a STOMP agent whose heads read 0 at ``[1, 0, 0]`` and
    ``next_q_value`` at ``[0, 1, 0]``, with a large negative average reward."""
    state = agent.init(jr.key(0))
    head_weight = jnp.array([[0.0, next_q_value, 0.0]], dtype=jnp.float32)
    learner_state = state.base_learner_state.replace(
        head_params=state.base_learner_state.head_params.replace(
            weights=tuple(
                head_weight for _ in state.base_learner_state.head_params.weights
            )
        )
    )
    state = state.replace(base_learner_state=learner_state)
    started = agent.start(state, jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32))
    return started.replace(
        base_average_reward=jnp.array(-2e38, dtype=jnp.float32)
    )


def test_stomp_update_applies_cancelled_td_target() -> None:
    """``R - rbar + bootstrap`` overflows; the rearranged target is finite.

    With reward ``2e38``, average reward ``-2e38`` (mass 1), and bootstrap
    ``-2e38``, the left-to-right target is ``inf`` while
    ``R - (rbar - bootstrap)`` is ``2e38``. The base update must apply with
    that TD error instead of dropping a valid transition.
    """
    agent = _agent()
    state = _cancelled_target_state(agent, next_q_value=-2e38)
    result = agent.update(
        state,
        jnp.asarray(2e38, dtype=jnp.float32),
        jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float32),
        jnp.asarray(1.0, dtype=jnp.float32),
    )
    assert bool(result.update_applied)
    assert float(result.td_error) == pytest.approx(float(np.float32(2e38)), rel=1e-6)
    assert int(result.state.step_count) == int(state.step_count) + 1
    assert bool(agent.state_valid(result.state))


def test_primitive_only_stomp_applies_cancelled_td_target() -> None:
    """The primitive-only STOMP path recovers the same cancelled TD target."""
    agent = STOMPAgent(
        STOMPConfig(subtask_specs=(), observation_dim=OBS_DIM, n_primitive_actions=N_PRIMITIVE)
    )
    state = _cancelled_target_state(agent, next_q_value=-2e38)
    result = agent.update(
        state,
        jnp.asarray(2e38, dtype=jnp.float32),
        jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float32),
        jnp.asarray(1.0, dtype=jnp.float32),
    )
    assert bool(result.update_applied)
    assert float(result.td_error) == pytest.approx(float(np.float32(2e38)), rel=1e-6)
    assert int(result.state.step_count) == int(state.step_count) + 1
    assert bool(agent.state_valid(result.state))


def test_option_model_planning_applies_cancelled_td_target() -> None:
    """A Dyna backup recovers the cancelled option-model target as well."""
    agent = STOMPAgent(
        STOMPConfig(
            subtask_specs=(
                SubtaskSpec(feature_index=0),
                SubtaskSpec(feature_index=1),
            ),
            observation_dim=OBS_DIM,
            n_primitive_actions=N_PRIMITIVE,
            option_planning_backups_per_step=1,
        )
    )
    state = _cancelled_target_state(agent, next_q_value=-2e38)
    models = OptionModelsState(
        cumreward_ema=jnp.zeros(N_OPTIONS, dtype=jnp.float32),
        env_return_ema=jnp.array([2e38, 0.0], dtype=jnp.float32),
        duration_ema=jnp.ones(N_OPTIONS, dtype=jnp.float32),
        baseline_mass_ema=jnp.array([1.0, 0.0], dtype=jnp.float32),
        discount_ema=jnp.ones(N_OPTIONS, dtype=jnp.float32),
        # Map anchor [1, 0, 0] to predicted-next [0, 1, 0]: delta [-1, +1, 0].
        next_state_weights=jnp.array(
            [
                [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ],
            dtype=jnp.float32,
        ),
        n_completions=jnp.array([1, 0], dtype=jnp.int32),
    )
    new_learner, count, mean_td = agent._apply_option_model_planning(
        state.base_learner_state,
        models,
        jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32),
        jnp.array(-2e38, dtype=jnp.float32),
        jnp.zeros((2,), dtype=jnp.uint32),
        jnp.ones((agent.config.n_total_actions,), dtype=jnp.bool_),
    )
    assert int(count) == 1
    assert float(mean_td) == pytest.approx(float(np.float32(2e38)), rel=1e-6)
    assert bool(
        jnp.any(
            new_learner.head_params.weights[N_PRIMITIVE]
            != state.base_learner_state.head_params.weights[N_PRIMITIVE]
        )
    )


def test_stomp_update_still_rejects_unrepresentable_td_target() -> None:
    """A target that stays outside float32 under both associations rejects."""
    agent = _agent()
    state = _cancelled_target_state(agent, next_q_value=3e38)
    state = state.replace(base_average_reward=jnp.array(-3e38, dtype=jnp.float32))
    result = agent.update(
        state,
        jnp.asarray(3e38, dtype=jnp.float32),
        jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float32),
        jnp.asarray(1.0, dtype=jnp.float32),
    )
    assert not bool(result.update_applied)
    assert float(result.td_error) == 0.0
    assert int(result.state.step_count) == int(state.step_count)


@pytest.mark.unit
class TestStompConfigScalarValidation:
    """STOMPConfig must reject non-finite/out-of-range scalar hyperparameters (#523)."""

    _STEP_SIZE_FIELDS = (
        "base_step_size",
        "base_avg_reward_step_size",
        "option_step_size",
        "option_avg_reward_step_size",
        "option_model_step_size",
    )
    _UNIT_INTERVAL_FIELDS = (
        "base_trace_decay",
        "option_trace_decay",
        "option_model_decay",
        "epsilon_base",
        "epsilon_option",
    )

    @staticmethod
    def _build(**overrides: float) -> STOMPConfig:
        return STOMPConfig(
            subtask_specs=(SubtaskSpec(feature_index=0),),
            observation_dim=OBS_DIM,
            n_primitive_actions=N_PRIMITIVE,
            **overrides,
        )

    @pytest.mark.parametrize("name", _STEP_SIZE_FIELDS)
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), -0.05])
    def test_rejects_invalid_step_sizes(self, name: str, value: float) -> None:
        with pytest.raises(ValueError, match=name):
            self._build(**{name: value})

    @pytest.mark.parametrize("name", _UNIT_INTERVAL_FIELDS)
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), -0.1, 1.5, 2.0])
    def test_rejects_invalid_unit_interval_scalars(self, name: str, value: float) -> None:
        with pytest.raises(ValueError, match=name):
            self._build(**{name: value})

    @pytest.mark.parametrize("name", _STEP_SIZE_FIELDS)
    @pytest.mark.parametrize("value", [0.0, 0.5])
    def test_accepts_valid_step_sizes(self, name: str, value: float) -> None:
        """Zero step size stays accepted: it is the supported learning-freeze boundary."""
        config = self._build(**{name: value})
        assert getattr(config, name) == value

    @pytest.mark.parametrize("name", _UNIT_INTERVAL_FIELDS)
    @pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
    def test_accepts_unit_interval_boundaries(self, name: str, value: float) -> None:
        config = self._build(**{name: value})
        assert getattr(config, name) == value

    def test_from_config_enforces_scalar_validation(self) -> None:
        payload = self._build().to_config()
        payload["base_step_size"] = float("nan")
        with pytest.raises(ValueError, match="base_step_size"):
            STOMPConfig.from_config(payload)


def test_subtask_spec_scalar_validation() -> None:
    with pytest.raises(ValueError, match="feature_index"):
        SubtaskSpec(feature_index=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="feature_index"):
        SubtaskSpec(feature_index=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_option_steps"):
        SubtaskSpec(feature_index=0, max_option_steps=True)  # type: ignore[arg-type]

    spec = SubtaskSpec(
        feature_index=np.int32(1),
        max_option_steps=np.int64(10),
    )
    assert type(spec.feature_index) is int
    assert type(spec.max_option_steps) is int
    assert spec.feature_index == 1
    assert spec.max_option_steps == 10


def test_stomp_config_integer_validation() -> None:
    with pytest.raises(ValueError, match="observation_dim"):
        STOMPConfig(observation_dim=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_primitive_actions"):
        STOMPConfig(n_primitive_actions=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="base_hidden_sizes"):
        STOMPConfig(base_hidden_sizes=(True,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="option_planning_backups_per_step"):
        STOMPConfig(option_planning_backups_per_step=True)  # type: ignore[arg-type]

    cfg = STOMPConfig(
        subtask_specs=(SubtaskSpec(feature_index=0),),
        observation_dim=np.int32(4),
        n_primitive_actions=np.int64(2),
        base_hidden_sizes=(np.int32(16), np.int64(8)),
        option_planning_backups_per_step=np.uint16(2),
    )
    assert type(cfg.observation_dim) is int
    assert type(cfg.n_primitive_actions) is int
    assert type(cfg.base_hidden_sizes[0]) is int
    assert type(cfg.base_hidden_sizes[1]) is int
    assert type(cfg.option_planning_backups_per_step) is int
    assert cfg.observation_dim == 4
    assert cfg.n_primitive_actions == 2
    assert cfg.base_hidden_sizes == (16, 8)
    assert cfg.option_planning_backups_per_step == 2


def test_stomp_closes_float32_schema_and_direct_resource_boundaries() -> None:
    spec = SubtaskSpec(
        feature_index=0,
        threshold=np.float64(0.5),
        pseudo_reward_scale=np.float32(1.0),
    )
    assert type(spec.threshold) is float
    assert type(spec.pseudo_reward_scale) is float
    with pytest.raises(ValueError, match="threshold"):
        SubtaskSpec(feature_index=0, threshold=1.0e100)

    last_legal_observation_dim = (2**29 - 1 - 23) // 4
    with pytest.raises(ValueError, match="update working set byte count"):
        STOMPConfig(observation_dim=last_legal_observation_dim, n_primitive_actions=1)
    with pytest.raises(ValueError, match="direct array bytes"):
        STOMPConfig(observation_dim=last_legal_observation_dim + 1, n_primitive_actions=1)

    measured_config = STOMPConfig(
        subtask_specs=(SubtaskSpec(feature_index=0), SubtaskSpec(feature_index=1)),
        observation_dim=3,
        n_primitive_actions=2,
        base_hidden_sizes=(4,),
    )
    measured_agent = STOMPAgent(measured_config)
    array_bytes = sum(
        int(leaf.nbytes)
        for leaf in jax.tree_util.tree_leaves(
            (measured_agent.init(jr.key(0)), measured_agent.spec_arrays)
        )
        if hasattr(leaf, "nbytes")
    )
    array_bytes += sum(
        int(getattr(measured_agent.spec_arrays, field.name).nbytes)
        for field in dataclasses.fields(STOMPSpecArrays)
    )
    assert 4 * _stomp_direct_array_scalars(measured_config) == array_bytes


@pytest.mark.unit
def test_stomp_from_config_preserves_historical_mapping_and_sequence_compatibility() -> None:
    class MappingSpoof:
        @property
        def __class__(self) -> type:  # type: ignore[override]
            return dict

        def __iter__(self) -> object:
            raise AssertionError("iteration hook executed")

        def __repr__(self) -> str:
            raise AssertionError("repr hook executed")

    class HostileMapping(Mapping[str, object]):
        def __getitem__(self, key: str) -> object:
            raise RuntimeError("getitem hook")

        def __iter__(self) -> Iterator[str]:
            raise RuntimeError("iteration hook")

        def __len__(self) -> int:
            return 1

    config = STOMPConfig(
        subtask_specs=(SubtaskSpec(feature_index=0),),
        observation_dim=2,
    )
    payload = config.to_config()
    payload["subtask_specs"] = tuple(payload["subtask_specs"])
    payload["base_hidden_sizes"] = tuple(payload["base_hidden_sizes"])
    payload["type"] = "historical-marker"
    assert STOMPConfig.from_config(MappingProxyType(payload)) == config

    partial = STOMPConfig.from_config(
        {
            "subtask_specs": ({"feature_index": np.int32(0)},),
            "observation_dim": np.int32(2),
            "base_step_size": np.float32(0.05),
        }
    )
    assert partial.subtask_specs == (SubtaskSpec(feature_index=0),)
    assert type(partial.observation_dim) is int
    assert type(partial.base_step_size) is float
    assert partial.option_planning_backups_per_step == 0

    with pytest.raises(ValueError, match="mapping"):
        STOMPConfig.from_config(MappingSpoof())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mapping could not be read"):
        STOMPConfig.from_config(HostileMapping())

    with pytest.raises(ValueError, match="invalid"):
        STOMPConfig.from_config({"unexpected_field": 1})

    for field, value in (
        ("subtask_specs", "not-a-sequence"),
        ("base_hidden_sizes", "not-a-sequence"),
    ):
        invalid = config.to_config()
        invalid[field] = value
        with pytest.raises(ValueError, match=field):
            STOMPConfig.from_config(invalid)

    for bad_spec, match in (
        ({"feature_index": True}, "feature_index"),
        ({"feature_index": 0, "threshold": "invalid"}, "threshold"),
    ):
        with pytest.raises(ValueError, match=match):
            STOMPConfig.from_config({"subtask_specs": (bad_spec,)})


def test_scan_preserves_base_learner_host_clocks() -> None:
    agent = _agent()
    state = agent.start(
        agent.init(jr.key(0)),
        jnp.array([0.5, -0.25, 1.0], dtype=jnp.float32),
    )
    birth = 1700000000.125
    uptime = 2**24 + 0.25
    state = state.replace(
        base_learner_state=state.base_learner_state.replace(
            birth_timestamp=birth,
            uptime_s=uptime,
        )
    )
    result = agent.scan(
        state,
        jnp.zeros((2,), dtype=jnp.float32),
        jnp.zeros((2, OBS_DIM), dtype=jnp.float32),
    )
    clocks = result.state.base_learner_state
    assert type(clocks.birth_timestamp) is float
    assert clocks.birth_timestamp == birth
    assert type(clocks.uptime_s) is float
    assert clocks.uptime_s == uptime


def _zeroed_base_heads(agent: STOMPAgent, state: STOMPState) -> STOMPState:
    """Zero base head weights/biases so TD errors are exact in trace tests."""
    learner_state = state.base_learner_state
    head_params = learner_state.head_params
    return state.replace(
        base_learner_state=learner_state.replace(
            head_params=head_params.replace(
                weights=tuple(jnp.zeros_like(w) for w in head_params.weights),
                biases=tuple(jnp.zeros_like(b) for b in head_params.biases),
            )
        )
    )


def _force_base_transition(state: STOMPState, obs: list[float], action: int) -> STOMPState:
    """Prime a base transition, as if the agent had just taken ``action``."""
    return state.replace(
        executing_option=jnp.asarray(-1, dtype=jnp.int32),
        base_last_obs=jnp.asarray(obs, dtype=jnp.float32),
        base_last_action=jnp.asarray(action, dtype=jnp.int32),
        last_primitive_action=jnp.asarray(action, dtype=jnp.int32),
    )


def _head_trace(state: STOMPState, head: int) -> tuple[list[float], float]:
    weights, bias = state.base_learner_state.head_traces[head]
    return [float(x) for x in jnp.asarray(weights).reshape(-1)], float(
        jnp.asarray(bias).reshape(-1)[0]
    )


def _head_params(state: STOMPState, head: int) -> tuple[list[float], float]:
    weights = state.base_learner_state.head_params.weights[head]
    bias = state.base_learner_state.head_params.biases[head]
    return [float(x) for x in jnp.asarray(weights).reshape(-1)], float(
        jnp.asarray(bias).reshape(-1)[0]
    )


def test_stomp_base_trace_decays_for_inactive_heads() -> None:
    """Inactive base heads must decay by prior discount * base_trace_decay.

    The base learner pre-scales every head trace by the prior transition discount
    and then applies its per-head decay only to the active head's trace:
    without the STOMP-side correction, an inactive head's trace misses the
    lam factor and is over-credited by lam**-k after k inactive steps.
    Both base-update sites are covered: the primitive-only path and the
    full update path with options configured.
    """
    one = jnp.asarray(1.0, dtype=jnp.float32)
    zero = jnp.asarray(0.0, dtype=jnp.float32)

    # Primitive-only path (no options configured).
    config = STOMPConfig(
        subtask_specs=(),
        observation_dim=2,
        n_primitive_actions=2,
        base_step_size=1.0,
        base_avg_reward_step_size=0.0,
        base_trace_decay=0.5,
        base_hidden_sizes=(),
        epsilon_base=0.0,
    )
    agent = STOMPAgent(config)
    state = _zeroed_base_heads(agent, agent.init(jr.key(0)))

    # Action 0 at [1, 0], reward 0: head 0 trace becomes ([1, 0], 1).
    state = _force_base_transition(state, [1.0, 0.0], 0)
    result = agent.update(state, zero, jnp.asarray([0.0, 1.0], dtype=jnp.float32), one)
    assert bool(result.update_applied)
    assert float(result.td_error) == 0.0
    assert _head_trace(result.state, 0) == ([1.0, 0.0], 1.0)

    # Action 1 elsewhere, reward 0: head 0 is inactive and must decay to
    # discount * lam = 0.5 of its trace, with weights untouched.
    state = _force_base_transition(result.state, [0.0, 1.0], 1)
    result = agent.update(state, zero, jnp.asarray([0.0, 0.0], dtype=jnp.float32), one)
    assert bool(result.update_applied)
    assert _head_trace(result.state, 0) == ([0.5, 0.0], 0.5)
    assert _head_params(result.state, 0) == ([0.0, 0.0], 0.0)

    # Action 0 again at [0, 0], reward 1, TD 1: the reactivated head's trace
    # is 0.5 * [0.5, 0] + [0, 0] = [0.25, 0] with bias 0.5 * 0.5 + 1 = 1.25,
    # and its weights move by exactly that trace (step size 1).
    state = _force_base_transition(result.state, [0.0, 0.0], 0)
    result = agent.update(state, one, jnp.asarray([0.0, 0.0], dtype=jnp.float32), one)
    assert bool(result.update_applied)
    assert float(result.td_error) == 1.0
    assert _head_trace(result.state, 0) == ([0.25, 0.0], 1.25)
    assert _head_params(result.state, 0) == ([0.25, 0.0], 1.25)

    # Full update path with one option configured (not executing).
    config = STOMPConfig(
        subtask_specs=(
            SubtaskSpec(
                feature_index=0,
                threshold=10.0,
                pseudo_reward_scale=1.0,
                max_option_steps=10,
            ),
        ),
        observation_dim=2,
        n_primitive_actions=2,
        base_step_size=1.0,
        base_avg_reward_step_size=0.0,
        base_trace_decay=0.5,
        base_hidden_sizes=(),
        epsilon_base=0.0,
        epsilon_option=0.0,
        option_planning_backups_per_step=0,
    )
    agent = STOMPAgent(config)
    state = _zeroed_base_heads(agent, agent.init(jr.key(0)))
    state = _force_base_transition(state, [1.0, 0.0], 0)
    result = agent.update(state, zero, jnp.asarray([0.0, 1.0], dtype=jnp.float32), one)
    assert bool(result.update_applied)
    assert _head_trace(result.state, 0) == ([1.0, 0.0], 1.0)
    state = _force_base_transition(result.state, [0.0, 1.0], 1)
    result = agent.update(state, zero, jnp.asarray([0.0, 0.0], dtype=jnp.float32), one)
    assert bool(result.update_applied)
    assert _head_trace(result.state, 0) == ([0.5, 0.0], 0.5)


def _trace_config(subtask_specs: tuple[SubtaskSpec, ...] = ()) -> STOMPConfig:
    return STOMPConfig(
        subtask_specs=subtask_specs,
        observation_dim=2,
        n_primitive_actions=2,
        base_step_size=1.0,
        base_avg_reward_step_size=0.0,
        base_trace_decay=0.5,
        base_hidden_sizes=(),
        epsilon_base=0.0,
    )


def test_stomp_base_trace_decays_by_prior_discount_on_terminal_step() -> None:
    """A terminal transition must not erase the carried base trace.

    The base trace decays by the discount into the current state, carried
    from the previous update; only the bootstrap uses this transition's
    discount (Sutton & Barto, 2nd ed., Sections 12.7-12.8). Decaying by the
    current discount turns the terminating step into TD(0): a zero
    terminating discount erases the carried trace before the terminal TD
    error is applied, so earlier state-actions lose their multi-step
    credit. The same prior-discount rule already governs the intra-option
    traces in this module and the differential-SARSA traces.
    """
    agent = STOMPAgent(_trace_config())
    state = _zeroed_base_heads(agent, agent.init(jr.key(0)))
    first = agent.update(
        _force_base_transition(state, [1.0, 0.0], 0),
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray([0.0, 1.0], dtype=jnp.float32),
        jnp.asarray(1.0, dtype=jnp.float32),
    )
    assert bool(first.update_applied)
    assert float(first.td_error) == pytest.approx(0.0)
    weights, bias = _head_trace(first.state, 0)
    assert weights == pytest.approx([1.0, 0.0])
    assert bias == pytest.approx(1.0)

    terminal = agent.update(
        _force_base_transition(first.state, [0.0, 1.0], 0),
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
    )
    assert bool(terminal.update_applied)
    assert float(terminal.td_error) == pytest.approx(1.0)
    # Prior discount 1.0 keeps the carried trace: 0.5 * [1, 0] plus the
    # current gradient [0, 1]. Decaying by the current discount 0.0 leaves
    # only [0, 1] and a bias step of 1.0.
    weights, bias = _head_params(terminal.state, 0)
    assert weights == pytest.approx([0.5, 1.0])
    assert bias == pytest.approx(1.5)
    assert float(first.state.base_previous_discount) == pytest.approx(1.0)
    assert float(terminal.state.base_previous_discount) == pytest.approx(0.0)


def test_stomp_base_trace_decays_by_prior_discount_when_discount_falls() -> None:
    """A falling but nonzero discount must not shrink the carried trace."""
    agent = STOMPAgent(_trace_config())
    state = _zeroed_base_heads(agent, agent.init(jr.key(0)))
    first = agent.update(
        _force_base_transition(state, [1.0, 0.0], 0),
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray([0.0, 1.0], dtype=jnp.float32),
        jnp.asarray(1.0, dtype=jnp.float32),
    )
    assert bool(first.update_applied)
    second = agent.update(
        _force_base_transition(first.state, [0.0, 1.0], 0),
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        jnp.asarray(0.5, dtype=jnp.float32),
    )
    assert bool(second.update_applied)
    assert float(second.td_error) == pytest.approx(1.0)
    # The trace decays by the prior discount 1.0, not the current 0.5:
    # 0.5 * [1, 0] + [0, 1]. The buggy decay gives [0.25, 1.0] / 1.25.
    weights, bias = _head_params(second.state, 0)
    assert weights == pytest.approx([0.5, 1.0])
    assert bias == pytest.approx(1.5)
    assert float(second.state.base_previous_discount) == pytest.approx(0.5)


def test_stomp_base_trace_decays_by_prior_discount_with_options() -> None:
    """The options-path base update follows the same prior-discount rule."""
    agent = STOMPAgent(
        _trace_config(subtask_specs=(SubtaskSpec(feature_index=0),))
    )
    state = _zeroed_base_heads(agent, agent.init(jr.key(0)))
    first = agent.update(
        _force_base_transition(state, [1.0, 0.0], 0),
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray([0.0, 1.0], dtype=jnp.float32),
        jnp.asarray(1.0, dtype=jnp.float32),
    )
    assert bool(first.update_applied)
    terminal = agent.update(
        _force_base_transition(first.state, [0.0, 1.0], 0),
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
    )
    assert bool(terminal.update_applied)
    assert float(terminal.td_error) == pytest.approx(1.0)
    weights, bias = _head_params(terminal.state, 0)
    assert weights == pytest.approx([0.5, 1.0])
    assert bias == pytest.approx(1.5)


@pytest.mark.parametrize("option_duration", [1, 3])
@pytest.mark.parametrize("final_discount", [0.0, 0.5, 1.0])
def test_stomp_option_termination_trace_decays_by_prior_macro_discount(
    option_duration: int, final_discount: float,
) -> None:
    """Old traces decay by the discount into the option's start state.

    The option's cumulative discount bootstraps this semi-MDP transition
    and decays eligibility on the next base update. Applying it before
    the current TD error would discard credit on terminal options and
    violate one-step option equivalence to primitive actions.
    """
    agent = STOMPAgent(
        _trace_config(subtask_specs=(SubtaskSpec(
            feature_index=0, threshold=10.0, max_option_steps=option_duration,
        ),))
    )
    state = _zeroed_base_heads(agent, agent.init(jr.key(0)))
    first = agent.update(
        _force_base_transition(state, [1.0, 0.0], 0),
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray([0.0, 1.0], dtype=jnp.float32),
        jnp.asarray(0.5, dtype=jnp.float32),
    )
    assert bool(first.update_applied)
    executing = first.state.replace(
        executing_option=jnp.asarray(0, dtype=jnp.int32),
        base_last_action=jnp.asarray(2, dtype=jnp.int32),
        last_primitive_action=jnp.asarray(0, dtype=jnp.int32),
        option_last_intra_action=jnp.asarray(0, dtype=jnp.int32),
        base_last_obs=jnp.asarray([0.0, 1.0], dtype=jnp.float32),
        option_start_obs=jnp.asarray([0.0, 1.0], dtype=jnp.float32),
        option_steps=jnp.asarray(0, dtype=jnp.int32),
        option_cumreward=jnp.asarray(0.0, dtype=jnp.float32),
        option_env_cumreward=jnp.asarray(0.0, dtype=jnp.float32),
        option_baseline_mass=jnp.asarray(0.0, dtype=jnp.float32),
        option_discount=jnp.asarray(1.0, dtype=jnp.float32),
    )
    for _ in range(option_duration - 1):
        progress = agent.update(
            executing,
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray([0.0, 1.0], dtype=jnp.float32),
            jnp.asarray(1.0, dtype=jnp.float32),
        )
        assert bool(progress.update_applied)
        assert not bool(progress.option_terminated)
        assert _head_trace(progress.state, 0) == ([1.0, 0.0], 1.0)
        assert float(progress.state.base_previous_discount) == pytest.approx(0.5)
        executing = progress.state

    terminated = agent.update(
        executing,
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.asarray([1.0, 0.0], dtype=jnp.float32),
        jnp.asarray(final_discount, dtype=jnp.float32),
    )
    assert bool(terminated.update_applied)
    assert bool(terminated.option_terminated)
    assert float(terminated.td_error) == pytest.approx(1.0)
    # The option head learns its gradient at the start state.
    weights, bias = _head_params(terminated.state, 2)
    assert weights == pytest.approx([0.0, 1.0])
    assert bias == pytest.approx(1.0)
    # The inactive head decays by prior discount 0.5 times lambda 0.5.
    # The current macro discount is stored for the next base update.
    weights, bias = _head_trace(terminated.state, 0)
    assert weights == pytest.approx([0.25, 0.0])
    assert bias == pytest.approx(0.25)
    # The stored discount is now the option's cumulative discount: the
    # semi-MDP transition discount into the termination state.
    assert float(terminated.state.base_previous_discount) == pytest.approx(final_discount)
    assert float(first.state.base_previous_discount) == pytest.approx(0.5)


def test_stomp_base_previous_discount_migrates_from_legacy_payload() -> None:
    """Payloads without the new field fill the continuing default (1.0)."""
    payload = stomp_state_to_checkpoint_payload(_state())
    payload.pop("base_previous_discount", None)

    migrated = load_stomp_state_with_migration(payload)

    assert float(migrated.base_previous_discount) == pytest.approx(1.0)

    old_format = load_stomp_state_with_migration(_old_format_payload(_state()))
    assert float(old_format.base_previous_discount) == pytest.approx(1.0)
    fresh = _agent().init(jr.key(1))
    assert float(fresh.base_previous_discount) == pytest.approx(1.0)
