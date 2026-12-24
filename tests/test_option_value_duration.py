"""Mechanism tests for conventional option value plus expected duration.

These are analytic and deterministic development tests, not held-out evidence
that Alberta Plan Step 5 is complete.
"""

import json
import math
from collections.abc import Iterator, Mapping
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.core.option_value_duration import (
    DURATION_HEAD,
    OptionValueDurationConfig,
    OptionValueDurationLearner,
    run_option_value_duration_from_arrays,
)

pytestmark = pytest.mark.unit


def test_config_roundtrip_validation_and_fixed_parameter_count() -> None:
    config = OptionValueDurationConfig(
        reward_step_size=0.2,
        duration_step_size=0.3,
        duration_floor=1e-4,
    )
    learner = OptionValueDurationLearner.from_config(
        OptionValueDurationLearner(3, config).to_config()
    )

    assert learner.n_options == 3
    assert learner.config == config
    assert learner.trainable_parameter_count(feature_dim=5) == 3 * 2 * 5
    chex.assert_shape(learner.init(5).weights, (3, 2, 5))

    with pytest.raises(ValueError, match="n_options"):
        OptionValueDurationLearner(0)
    with pytest.raises(ValueError, match="reward_step_size"):
        OptionValueDurationConfig(reward_step_size=-0.1)
    with pytest.raises(ValueError, match="duration_step_size"):
        OptionValueDurationConfig(duration_step_size=-0.1)
    with pytest.raises(ValueError, match="duration_floor"):
        OptionValueDurationConfig(duration_floor=0.0)
    for invalid in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="reward_step_size"):
            OptionValueDurationConfig(reward_step_size=invalid)
        with pytest.raises(ValueError, match="duration_step_size"):
            OptionValueDurationConfig(duration_step_size=invalid)
        with pytest.raises(ValueError, match="duration_floor"):
            OptionValueDurationConfig(duration_floor=invalid)


@pytest.mark.parametrize(
    "field",
    ("reward_step_size", "duration_step_size", "duration_floor"),
)
@pytest.mark.parametrize(
    "invalid",
    (
        True,
        np.bool_(True),
        "0.1",
        1.0 + 0.0j,
        Decimal("0.1"),
        jnp.asarray(0.1, dtype=jnp.float32),
    ),
)
def test_config_rejects_boolean_and_non_real_scalar_inputs(
    field: str,
    invalid: object,
) -> None:
    with pytest.raises(ValueError, match=field):
        OptionValueDurationConfig(**{field: invalid})


@pytest.mark.parametrize(
    ("field", "invalid"),
    (
        ("reward_step_size", Fraction(-1, 10**400)),
        ("duration_step_size", Fraction(-1, 10**400)),
        ("duration_floor", Fraction(-1, 10**400)),
        ("reward_step_size", Fraction(1, 10**400)),
        ("duration_step_size", Fraction(1, 10**400)),
        ("duration_floor", Fraction(1, 10**400)),
        ("reward_step_size", 3.5e38),
        ("duration_step_size", 3.5e38),
        ("duration_floor", 3.5e38),
    ),
)
def test_config_enforces_exact_domain_and_float32_sink_bounds(
    field: str,
    invalid: object,
) -> None:
    with pytest.raises(ValueError, match=field):
        OptionValueDurationConfig(**{field: invalid})


def test_config_uses_direct_float32_narrowing_without_double_rounding() -> None:
    overflow_midpoint = np.ldexp(
        np.longdouble(2) - np.ldexp(np.longdouble(1), -24),
        127,
    )
    largest_finite_input = np.nextafter(
        overflow_midpoint,
        np.longdouble("-inf"),
    )

    reward = OptionValueDurationConfig(reward_step_size=largest_finite_input)
    duration = OptionValueDurationConfig(duration_step_size=largest_finite_input)
    floor = OptionValueDurationConfig(duration_floor=largest_finite_input)

    for value in (
        reward.reward_step_size,
        duration.duration_step_size,
        floor.duration_floor,
    ):
        assert type(value) is float
        assert bool(np.isfinite(np.asarray(value, dtype=np.float32)))


@pytest.mark.parametrize(
    "field",
    ("reward_step_size", "duration_step_size", "duration_floor"),
)
def test_config_rounds_exact_rationals_to_float32_with_ties_to_even(field: str) -> None:
    midpoint = Fraction(1, 1) + Fraction(1, 2**24)
    offset = Fraction(1, 2**60)
    next_float32 = np.nextafter(
        np.float32(1.0),
        np.float32(2.0),
        dtype=np.float32,
    )

    below = OptionValueDurationConfig(**{field: midpoint - offset})
    tie = OptionValueDurationConfig(**{field: midpoint})
    above = OptionValueDurationConfig(**{field: midpoint + offset})

    assert getattr(below, field) == 1.0
    assert getattr(tie, field) == 1.0
    assert getattr(above, field) == float(next_float32)


@pytest.mark.parametrize(
    "field",
    ("reward_step_size", "duration_step_size", "duration_floor"),
)
def test_config_enforces_exact_float32_underflow_and_overflow_midpoints(field: str) -> None:
    minimum_subnormal = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
    underflow_midpoint = Fraction(1, 2**150)
    overflow_midpoint = Fraction(((2**24 - 1) * 2**104) + 2**103)

    with pytest.raises(ValueError, match=field):
        OptionValueDurationConfig(**{field: underflow_midpoint})
    above_underflow = OptionValueDurationConfig(
        **{field: underflow_midpoint + Fraction(1, 2**200)}
    )
    assert getattr(above_underflow, field) == minimum_subnormal

    below_overflow = OptionValueDurationConfig(**{field: overflow_midpoint - 1})
    assert getattr(below_overflow, field) == float(np.finfo(np.float32).max)
    with pytest.raises(ValueError, match=field):
        OptionValueDurationConfig(**{field: overflow_midpoint})


def test_config_canonicalizes_real_scalars_and_preserves_builtin_float_payload() -> None:
    builtin = OptionValueDurationConfig(
        reward_step_size=0.1,
        duration_step_size=0.2,
        duration_floor=1.0e-4,
    )
    assert builtin.to_config() == {
        "type": "OptionValueDurationConfig",
        "reward_step_size": 0.1,
        "duration_step_size": 0.2,
        "duration_floor": 1.0e-4,
    }

    config = OptionValueDurationConfig(
        reward_step_size=np.float64(0.25),
        duration_step_size=np.int64(1),
        duration_floor=Fraction(1, 4),
    )
    payload = config.to_config()

    assert type(config.reward_step_size) is float
    assert type(config.duration_step_size) is float
    assert type(config.duration_floor) is float
    json.dumps(payload, allow_nan=False)
    assert OptionValueDurationConfig.from_config(payload) == config

    signed_zero = OptionValueDurationConfig(
        reward_step_size=-0.0,
        duration_step_size=-0.0,
    )
    assert math.copysign(1.0, signed_zero.reward_step_size) < 0.0
    assert math.copysign(1.0, signed_zero.duration_step_size) < 0.0


def test_two_head_td_targets_and_updates_match_exact_analytic_values() -> None:
    learner = OptionValueDurationLearner(
        2,
        OptionValueDurationConfig(
            reward_step_size=0.1,
            duration_step_size=0.2,
        ),
    )
    initial_weights = jnp.array(
        [
            [[2.0, -1.0], [0.5, 1.5]],
            [[7.0, 8.0], [9.0, 10.0]],
        ],
        dtype=jnp.float32,
    )
    state = learner.init(2).replace(weights=initial_weights)  # type: ignore[attr-defined]

    result = jax.jit(learner.update)(
        state,
        jnp.array([1.0, 2.0], dtype=jnp.float32),
        jnp.array(0, dtype=jnp.int32),
        jnp.array(3.0, dtype=jnp.float32),
        jnp.array([2.0, -1.0], dtype=jnp.float32),
        jnp.array(0.75, dtype=jnp.float32),
    )

    # predictions = [0, 3.5], next_predictions = [5, -0.5].
    # targets = [3, 1] + 0.75 * next_predictions = [6.75, 0.625].
    chex.assert_trees_all_close(
        result.predictions,
        jnp.array([0.0, 3.5], dtype=jnp.float32),
    )
    chex.assert_trees_all_close(
        result.next_predictions,
        jnp.array([5.0, -0.5], dtype=jnp.float32),
    )
    chex.assert_trees_all_close(
        result.td_targets,
        jnp.array([6.75, 0.625], dtype=jnp.float32),
    )
    chex.assert_trees_all_close(
        result.td_errors,
        jnp.array([6.75, -2.875], dtype=jnp.float32),
    )
    chex.assert_trees_all_close(
        result.state.weights[0],
        jnp.array([[2.675, 0.35], [-0.075, 0.35]], dtype=jnp.float32),
        atol=1e-6,
    )
    chex.assert_trees_all_close(result.state.weights[1], initial_weights[1])
    chex.assert_trees_all_equal(
        result.state.option_update_counts,
        jnp.array([1, 0], dtype=jnp.int32),
    )
    assert int(result.state.step_count) == 1


def test_applied_update_saturates_lifetime_counters_without_wrapping() -> None:
    learner = OptionValueDurationLearner(1)
    int32_max = jnp.iinfo(jnp.int32).max
    state = learner.init(1).replace(  # type: ignore[attr-defined]
        option_update_counts=jnp.array([int32_max], dtype=jnp.int32),
        step_count=jnp.array(int32_max, dtype=jnp.int32),
    )

    result = learner.update(
        state,
        jnp.array([1.0], dtype=jnp.float32),
        jnp.array(0, dtype=jnp.int32),
        jnp.array(1.0, dtype=jnp.float32),
        jnp.array([1.0], dtype=jnp.float32),
        jnp.array(0.0, dtype=jnp.float32),
    )

    assert bool(result.update_applied)
    assert not bool(jnp.array_equal(result.state.weights, state.weights))
    assert int(result.state.option_update_counts[0]) == int32_max
    assert int(result.state.step_count) == int32_max


def test_termination_discount_zeros_bootstrap_and_no_average_reward_is_subtracted() -> None:
    learner = OptionValueDurationLearner(
        1,
        OptionValueDurationConfig(
            reward_step_size=0.0,
            duration_step_size=0.0,
        ),
    )
    state = learner.init(1).replace(  # type: ignore[attr-defined]
        weights=jnp.array([[[2.0], [7.0]]], dtype=jnp.float32)
    )

    result = learner.update(
        state,
        jnp.array([1.0], dtype=jnp.float32),
        jnp.array(0, dtype=jnp.int32),
        jnp.array(5.0, dtype=jnp.float32),
        jnp.array([100.0], dtype=jnp.float32),
        jnp.array(0.0, dtype=jnp.float32),
    )

    # An arbitrarily large next prediction cannot leak through termination.
    # The conventional reward target is the raw reward, not reward minus rbar.
    chex.assert_trees_all_close(
        result.td_targets,
        jnp.array([5.0, 1.0], dtype=jnp.float32),
    )
    assert not hasattr(result.state, "average_reward")


def test_termination_does_not_multiply_inf_next_prediction() -> None:
    """gamma=0 * inf V(s') is 0*inf = NaN and would freeze both option heads."""
    learner = OptionValueDurationLearner(
        1,
        OptionValueDurationConfig(
            reward_step_size=0.1,
            duration_step_size=0.0,
        ),
    )
    state = learner.init(1).replace(  # type: ignore[attr-defined]
        weights=jnp.array([[[2.0], [7.0]]], dtype=jnp.float32)
    )
    next_obs = jnp.array([jnp.inf], dtype=jnp.float32)
    raw = jnp.asarray(0.0, dtype=jnp.float32) * (jnp.array([2.0], dtype=jnp.float32) @ next_obs)
    assert not bool(jnp.isfinite(raw))

    result = learner.update(
        state,
        jnp.array([1.0], dtype=jnp.float32),
        jnp.array(0, dtype=jnp.int32),
        jnp.array(5.0, dtype=jnp.float32),
        next_obs,
        jnp.array(0.0, dtype=jnp.float32),
    )

    chex.assert_trees_all_close(
        result.td_targets,
        jnp.array([5.0, 1.0], dtype=jnp.float32),
    )
    chex.assert_tree_all_finite(result.state.weights)
    chex.assert_tree_all_finite(result.next_predictions)
    assert bool(result.update_applied)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_overflowing_reward_sum_keeps_finite_cancelled_td(sign: float) -> None:
    """``reward + V(s')`` can overflow while ``reward + (V(s') - V(s))`` is finite.

    Both the current prediction and the bootstrap are ``sign * 2e38`` and the
    reward matches them, so the conventional TD error is that reward. The
    left-associated sum is not a float32 value and must not drop the reward head.
    """
    learner = OptionValueDurationLearner(
        1,
        OptionValueDurationConfig(reward_step_size=0.1, duration_step_size=0.2),
    )
    magnitude = np.float32(sign * 2.0e38)
    state = learner.init(1).replace(  # type: ignore[attr-defined]
        weights=jnp.asarray([[[magnitude], [0.0]]], dtype=jnp.float32)
    )
    obs = jnp.ones((1,), dtype=jnp.float32)
    reward = jnp.asarray(magnitude, dtype=jnp.float32)
    option = jnp.asarray(0, dtype=jnp.int32)
    discount = jnp.asarray(1.0, dtype=jnp.float32)
    reward_step = np.float32(learner.config.reward_step_size)
    duration_step = np.float32(learner.config.duration_step_size)
    expected_reward_weight = np.float32(magnitude + reward_step * magnitude)

    with jax.disable_jit():
        eager = learner.update(state, obs, option, reward, obs, discount)
    compiled = jax.jit(learner.update)(state, obs, option, reward, obs, discount)

    for result in (eager, compiled):
        assert bool(result.head_updates_applied[0])
        assert bool(result.head_updates_applied[1])
        np.testing.assert_array_equal(np.asarray(result.td_errors[0]), magnitude)
        np.testing.assert_array_equal(
            np.asarray(result.state.weights[0, 0, 0]),
            expected_reward_weight,
        )
        np.testing.assert_array_equal(
            np.asarray(result.state.weights[0, 1, 0]),
            duration_step,
        )
        assert bool(np.isfinite(np.asarray(result.td_targets)).all())
        assert int(result.state.step_count) == 1


@pytest.mark.parametrize(
    ("next_feature", "reward_step_size"),
    [(0.0, 0.1), (1.0, 1.0)],
)
def test_unrepresentable_reward_update_still_rejects_the_reward_head(
    next_feature: float,
    reward_step_size: float,
) -> None:
    """Do not apply a reward step whose TD error or weight is not float32."""
    learner = OptionValueDurationLearner(
        1,
        OptionValueDurationConfig(
            reward_step_size=reward_step_size,
            duration_step_size=0.0,
        ),
    )
    magnitude = np.float32(2.0e38)
    reward_weight = np.float32(-magnitude if next_feature == 0.0 else magnitude)
    state = learner.init(1).replace(  # type: ignore[attr-defined]
        weights=jnp.asarray([[[reward_weight], [0.0]]], dtype=jnp.float32)
    )
    obs = jnp.ones((1,), dtype=jnp.float32)
    reward = jnp.asarray(magnitude, dtype=jnp.float32)
    option = jnp.asarray(0, dtype=jnp.int32)
    discount = jnp.asarray(1.0, dtype=jnp.float32)
    next_obs = jnp.asarray([next_feature], dtype=jnp.float32)

    with jax.disable_jit():
        eager = learner.update(state, obs, option, reward, next_obs, discount)
    compiled = jax.jit(learner.update)(state, obs, option, reward, next_obs, discount)

    for result in (eager, compiled):
        assert not bool(result.head_updates_applied[0])
        np.testing.assert_array_equal(np.asarray(result.td_errors[0]), np.float32(0.0))
        np.testing.assert_array_equal(
            np.asarray(result.state.weights[0, 0]),
            np.asarray(state.weights[0, 0]),
        )


def test_reward_rate_prediction_preserves_raw_duration_and_floors_only_score() -> None:
    learner = OptionValueDurationLearner(
        2,
        OptionValueDurationConfig(duration_floor=0.5),
    )
    state = learner.init(1).replace(  # type: ignore[attr-defined]
        weights=jnp.array(
            [
                [[6.0], [10.0]],
                [[4.0], [0.0]],
            ],
            dtype=jnp.float32,
        )
    )

    prediction = learner.predict(state, jnp.array([1.0], dtype=jnp.float32))

    chex.assert_trees_all_close(
        prediction.reward_values,
        jnp.array([6.0, 4.0], dtype=jnp.float32),
    )
    chex.assert_trees_all_close(
        prediction.durations,
        jnp.array([10.0, 0.0], dtype=jnp.float32),
    )
    chex.assert_trees_all_close(
        prediction.reward_rates,
        jnp.array([0.6, 8.0], dtype=jnp.float32),
    )


@pytest.mark.parametrize("invalid", [jnp.nan, jnp.inf, -jnp.inf])
def test_prediction_fails_closed_on_nonfinite_observation(invalid: float) -> None:
    learner = OptionValueDurationLearner(2)
    state = learner.init(2).replace(
        weights=jnp.ones((2, 2, 2), dtype=jnp.float32)
    )
    observation = jnp.asarray([1.0, invalid], dtype=jnp.float32)

    heads = learner.predict_heads(state, observation)
    prediction = learner.predict(state, observation)

    chex.assert_trees_all_equal(heads, jnp.zeros((2, 2), dtype=jnp.float32))
    chex.assert_trees_all_equal(
        prediction.reward_values,
        jnp.zeros((2,), dtype=jnp.float32),
    )
    chex.assert_trees_all_equal(
        prediction.durations,
        jnp.zeros((2,), dtype=jnp.float32),
    )
    chex.assert_trees_all_equal(
        prediction.reward_rates,
        jnp.zeros((2,), dtype=jnp.float32),
    )


def test_prediction_fails_closed_on_overflow_from_finite_inputs() -> None:
    """A finite observation must not publish infinite heads or NaN reward rates."""
    learner = OptionValueDurationLearner(2)
    state = learner.init(1).replace(
        weights=jnp.full((2, 2, 1), 2.0, dtype=jnp.float32)
    )
    observation = jnp.asarray([np.finfo(np.float32).max], dtype=jnp.float32)

    heads = learner.predict_heads(state, observation)
    prediction = learner.predict(state, observation)

    zeros = jnp.zeros((2,), dtype=jnp.float32)
    chex.assert_trees_all_equal(heads, jnp.zeros((2, 2), dtype=jnp.float32))
    chex.assert_trees_all_equal(prediction.reward_values, zeros)
    chex.assert_trees_all_equal(prediction.durations, zeros)
    chex.assert_trees_all_equal(prediction.reward_rates, zeros)


def test_prediction_fails_closed_on_reward_rate_overflow() -> None:
    """Finite heads can still overflow the division by the duration floor."""
    learner = OptionValueDurationLearner(
        2,
        config=OptionValueDurationConfig(duration_floor=0.5),
    )
    state = learner.init(1).replace(
        weights=jnp.array(
            [[[np.finfo(np.float32).max], [0.1]], [[1.0], [1.0]]],
            dtype=jnp.float32,
        )
    )

    prediction = learner.predict(state, jnp.array([1.0], dtype=jnp.float32))

    zeros = jnp.zeros((2,), dtype=jnp.float32)
    chex.assert_trees_all_equal(prediction.reward_values, zeros)
    chex.assert_trees_all_equal(prediction.durations, zeros)
    chex.assert_trees_all_equal(prediction.reward_rates, zeros)


def test_infinite_reward_on_zero_feature_does_not_poison_duration_head() -> None:
    """Inf reward is 0*inf = NaN on a silent feature of the reward head.

    The duration head's TD error stays finite. Map NaN products back to the
    previous weight so that head can keep learning, and leave genuine infs.
    """
    learner = OptionValueDurationLearner(
        1,
        OptionValueDurationConfig(reward_step_size=0.1, duration_step_size=0.2),
    )
    state = learner.init(2)
    obs = jnp.array([0.0, 1.0], dtype=jnp.float32)
    nxt = jnp.array([0.0, 1.0], dtype=jnp.float32)
    option = jnp.array(0, dtype=jnp.int32)
    discount = jnp.array(0.0, dtype=jnp.float32)

    poisoned = learner.update(
        state, obs, option, jnp.array(jnp.inf, dtype=jnp.float32), nxt, discount
    )
    assert not bool(jnp.any(jnp.isnan(poisoned.state.weights)))
    chex.assert_tree_all_finite(poisoned.state.weights[0, DURATION_HEAD])
    chex.assert_trees_all_close(
        poisoned.state.weights[0, 0, 0],
        state.weights[0, 0, 0],
    )
    assert bool(poisoned.update_applied)
    chex.assert_trees_all_equal(
        poisoned.head_updates_applied,
        jnp.array([False, True]),
    )
    assert float(poisoned.td_errors[0]) == 0.0
    assert bool(jnp.isfinite(poisoned.td_errors[DURATION_HEAD]))

    recovered = learner.update(
        poisoned.state, obs, option, jnp.array(1.0, dtype=jnp.float32), nxt, discount
    )
    assert not bool(jnp.any(jnp.isnan(recovered.state.weights)))
    chex.assert_tree_all_finite(recovered.state.weights[0, DURATION_HEAD])
    assert bool(recovered.update_applied)
    assert bool(jnp.all(recovered.head_updates_applied))


@pytest.mark.parametrize(
    "integer_type",
    [
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.longlong,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.ulonglong,
    ],
)
def test_option_duration_canonicalizes_numpy_integer_family(integer_type) -> None:
    learner = OptionValueDurationLearner(integer_type(2))

    assert type(learner.n_options) is int
    assert learner.trainable_parameter_count(integer_type(3)) == 12
    assert learner.init(integer_type(3)).weights.shape == (2, 2, 3)


@pytest.mark.parametrize("field", ["n_options", "feature_dim"])
def test_option_duration_rejects_hostile_integer_subclasses(field: str) -> None:
    class HostileInt(int):
        def __index__(self) -> int:
            raise AssertionError("untrusted index hook executed")

        def __repr__(self) -> str:
            raise AssertionError("untrusted repr hook executed")

    if field == "n_options":
        with pytest.raises(ValueError, match=field):
            OptionValueDurationLearner(HostileInt(2))
    else:
        learner = OptionValueDurationLearner(2)
        with pytest.raises(ValueError, match=field):
            learner.init(HostileInt(3))


def test_option_duration_float_subclasses_are_rejected_without_hooks() -> None:
    class CountingFloat(float):
        def __new__(cls):
            instance = super().__new__(cls, 0.25)
            instance.calls = 0
            return instance

        def as_integer_ratio(self) -> tuple[int, int]:
            self.calls += 1
            return (1, 4)

    value = CountingFloat()
    with pytest.raises(ValueError, match="reward_step_size"):
        OptionValueDurationConfig(reward_step_size=value)
    assert value.calls == 0

    class ExplodingFloat(float):
        def as_integer_ratio(self) -> tuple[int, int]:
            raise RuntimeError("hostile ratio")

        def __repr__(self) -> str:
            raise AssertionError("untrusted repr hook executed")

    with pytest.raises(ValueError, match="reward_step_size"):
        OptionValueDurationConfig(reward_step_size=ExplodingFloat(0.25))


def test_option_duration_rejects_builtin_float32_underflow() -> None:
    with pytest.raises(ValueError, match="reward_step_size"):
        OptionValueDurationConfig(reward_step_size=1.0e-50)


def test_option_duration_config_preserves_historical_loader_forms() -> None:
    class ConfigSubclass(OptionValueDurationConfig):
        pass

    with pytest.raises(ValueError, match="actual OptionValueDurationConfig"):
        OptionValueDurationLearner(2, ConfigSubclass())

    learner_payload = OptionValueDurationLearner(2).to_config()
    learner_payload["n_options"] = np.int32(2)
    restored = OptionValueDurationLearner.from_config(MappingProxyType(learner_payload))
    assert restored.n_options == 2

    config_payload = {"type": "historical-marker", "reward_step_size": np.float32(0.25)}
    config = OptionValueDurationConfig.from_config(MappingProxyType(config_payload))
    assert config.reward_step_size == 0.25
    assert config.duration_step_size == 0.1

    learner_payload["type"] = "historical-learner-marker"
    assert OptionValueDurationLearner.from_config(learner_payload).n_options == 2


def test_option_duration_loaders_normalize_hostile_mapping_failures_without_repr() -> None:
    class HostileMapping(Mapping[str, object]):
        def __getitem__(self, key: str) -> object:
            raise RuntimeError("hostile mapping")

        def __iter__(self) -> Iterator[str]:
            raise RuntimeError("hostile mapping")

        def __len__(self) -> int:
            raise RuntimeError("hostile mapping")

        def __repr__(self) -> str:
            raise AssertionError("untrusted repr hook executed")

    with pytest.raises(ValueError, match="readable mapping"):
        OptionValueDurationConfig.from_config(HostileMapping())
    with pytest.raises(ValueError, match="readable mapping"):
        OptionValueDurationLearner.from_config(HostileMapping())


def test_option_duration_resource_formula_matches_materialized_state() -> None:
    learner = OptionValueDurationLearner(3)
    state = learner.init(5)
    actual_bytes = sum(
        int(leaf.nbytes)
        for leaf in jax.tree_util.tree_leaves(state)
        if hasattr(leaf, "nbytes")
    )

    assert learner.persistent_resource_budget(5) == {
        "trainable_parameters": 30,
        "persistent_scalars": 34,
        "persistent_bytes": actual_bytes,
    }


def test_option_duration_resource_limit_precedes_allocation(monkeypatch) -> None:
    learner = OptionValueDurationLearner(1)
    last_valid = ((256 * 1024 * 1024 // 4) - 2) // 2
    assert learner.persistent_resource_budget(last_valid)["persistent_bytes"] <= 256 * 1024 * 1024

    monkeypatch.setattr(
        jnp,
        "zeros",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("allocation began before resource preflight")
        ),
    )
    with pytest.raises(ValueError, match="256 MiB"):
        learner.init(last_valid + 1)

    last_valid_options = ((256 * 1024 * 1024 // 4) - 1) // 3
    OptionValueDurationLearner(last_valid_options)
    with pytest.raises(ValueError, match="256 MiB"):
        OptionValueDurationLearner(last_valid_options + 1)


def test_option_duration_runtime_shape_dtype_and_state_contracts() -> None:
    learner = OptionValueDurationLearner(2)
    state = learner.init(3)
    malformed = state.replace(weights=jnp.zeros((2, 3), dtype=jnp.float32))
    with pytest.raises(ValueError, match="state.weights"):
        learner.predict(malformed, jnp.ones(3, dtype=jnp.float32))

    with pytest.raises(ValueError, match="observation"):
        learner.predict(state, jnp.ones((1, 3), dtype=jnp.float32))
    with pytest.raises(ValueError, match="dtype"):
        learner.predict(state, jnp.ones(3, dtype=jnp.int32))
    with pytest.raises(ValueError, match="option_index"):
        learner.update(
            state,
            jnp.ones(3, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.ones(3, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
        )

    class HostileArray:
        @property
        def ndim(self):
            raise RuntimeError("hostile shape")

        def __repr__(self) -> str:
            raise AssertionError("untrusted repr hook executed")

    hostile_state = state.replace(weights=HostileArray())
    with pytest.raises(ValueError, match="readable shape and dtype"):
        learner._require_state_contract(hostile_state)


def test_option_duration_invalid_dynamic_state_is_held_atomically() -> None:
    learner = OptionValueDurationLearner(1)
    state = learner.init(1).replace(
        option_update_counts=jnp.asarray([-1], dtype=jnp.int32)
    )
    result = learner.update(
        state,
        jnp.ones(1, dtype=jnp.float32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.ones(1, dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
    )

    chex.assert_trees_all_equal(result.state.weights, state.weights)
    chex.assert_trees_all_equal(
        result.state.option_update_counts, state.option_update_counts
    )
    chex.assert_trees_all_equal(result.state.step_count, state.step_count)
    assert not bool(result.update_applied)


def test_option_duration_array_runner_requires_exact_shapes() -> None:
    learner = OptionValueDurationLearner(1)
    state = learner.init(2)
    with pytest.raises(ValueError, match="option_indices"):
        run_option_value_duration_from_arrays(
            learner,
            state,
            jnp.ones((2, 2), dtype=jnp.float32),
            jnp.zeros((2, 1), dtype=jnp.int32),
            jnp.ones((2,), dtype=jnp.float32),
            jnp.ones((2, 2), dtype=jnp.float32),
            jnp.zeros((2,), dtype=jnp.float32),
        )


def test_array_runner_rejects_without_dispatching_hostile_metadata() -> None:
    """Identity validation must precede even shape and dtype property access."""

    class _HostileMetadata:
        shape_reads = 0
        dtype_reads = 0

        @property
        def shape(self) -> tuple[int, ...]:
            type(self).shape_reads += 1
            raise AssertionError("shape property must not run")

        @property
        def dtype(self) -> np.dtype[np.int32]:
            type(self).dtype_reads += 1
            raise AssertionError("dtype property must not run")

    learner = OptionValueDurationLearner(3, OptionValueDurationConfig())
    state = learner.init(2)
    steps = 2
    observations = jnp.zeros((steps, 2), dtype=jnp.float32)
    next_observations = jnp.zeros((steps, 2), dtype=jnp.float32)
    rewards = jnp.zeros((steps,), dtype=jnp.float32)
    discounts = jnp.zeros((steps,), dtype=jnp.float32)

    with pytest.raises(TypeError, match="trusted array metadata"):
        run_option_value_duration_from_arrays(
            learner,
            state,
            observations,
            _HostileMetadata(),
            rewards,
            next_observations,
            discounts,
        )
    assert _HostileMetadata.shape_reads == 0
    assert _HostileMetadata.dtype_reads == 0


def test_array_runner_rejects_spoofed_metadata_without_conversion() -> None:
    """Plausible public metadata must not authorize an arbitrary conversion hook."""

    class _SpoofedArray:
        shape = (2,)
        dtype = np.dtype(np.float32)
        class_reads = 0
        conversions = 0

        @property
        def __class__(self) -> type[jax.Array]:
            type(self).class_reads += 1
            return jax.Array

        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            type(self).conversions += 1
            raise AssertionError("array conversion hook must not run")

    learner = OptionValueDurationLearner(3, OptionValueDurationConfig())
    state = learner.init(2)
    observations = jnp.zeros((2, 2), dtype=jnp.float32)
    option_indices = jnp.zeros((2,), dtype=jnp.int32)
    next_observations = jnp.zeros((2, 2), dtype=jnp.float32)
    discounts = jnp.zeros((2,), dtype=jnp.float32)

    with pytest.raises(TypeError, match="trusted array metadata"):
        run_option_value_duration_from_arrays(
            learner,
            state,
            observations,
            option_indices,
            _SpoofedArray(),
            next_observations,
            discounts,
        )
    assert _SpoofedArray.class_reads == 0
    assert _SpoofedArray.conversions == 0


def test_array_runner_still_accepts_trusted_arrays() -> None:
    """The metadata gate must not reject the arrays the runner already supports."""
    learner = OptionValueDurationLearner(3, OptionValueDurationConfig())
    state = learner.init(2)
    steps = 2
    result = run_option_value_duration_from_arrays(
        learner,
        state,
        jnp.zeros((steps, 2), dtype=jnp.float32),
        np.zeros((steps,), dtype=np.int32),
        jnp.zeros((steps,), dtype=jnp.float32),
        jnp.zeros((steps, 2), dtype=jnp.float32),
        jnp.zeros((steps,), dtype=jnp.float32),
    )
    chex.assert_tree_all_finite(result.predictions)


def test_array_runner_accepts_jax_arrays_under_jit() -> None:
    learner = OptionValueDurationLearner(3, OptionValueDurationConfig())
    state = learner.init(2)
    observations = jnp.zeros((2, 2), dtype=jnp.float32)
    option_indices = jnp.zeros((2,), dtype=jnp.int32)
    rewards = jnp.zeros((2,), dtype=jnp.float32)
    discounts = jnp.zeros((2,), dtype=jnp.float32)

    compiled = jax.jit(
        lambda obs, indices, rs, next_obs, ds: run_option_value_duration_from_arrays(
            learner, state, obs, indices, rs, next_obs, ds
        )
    )
    result = compiled(observations, option_indices, rewards, observations, discounts)
    chex.assert_tree_all_finite(result.predictions)


def test_array_runner_preserves_initialized_host_clocks() -> None:
    """Host clocks must survive the device scan as exact Python floats."""

    learner = OptionValueDurationLearner(n_options=2)
    state = learner.init(2).replace(birth_timestamp=1700000000.125, uptime_s=12.5)
    observations = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    result = run_option_value_duration_from_arrays(
        learner,
        state,
        observations,
        jnp.array([0, 1], dtype=jnp.int32),
        jnp.array([0.5, -0.25], dtype=jnp.float32),
        observations[::-1],
        jnp.array([0.9, 0.0], dtype=jnp.float32),
    )
    assert type(result.state.birth_timestamp) is float
    assert result.state.birth_timestamp == 1700000000.125
    assert type(result.state.uptime_s) is float
    assert result.state.uptime_s >= 12.5


def test_array_runner_finishes_device_work_before_stopping_uptime_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    from types import SimpleNamespace

    import alberta_framework.core.option_value_duration as module

    learner = OptionValueDurationLearner(3, OptionValueDurationConfig())
    state = learner.init(5)
    steps = 2
    observations = jnp.full((steps, 5), 0.1, dtype=jnp.float32)
    option_indices = jnp.zeros((steps,), dtype=jnp.int32)
    rewards = jnp.full((steps,), 0.2, dtype=jnp.float32)
    discounts = jnp.full((steps,), 0.9, dtype=jnp.float32)
    real_scan = jax.lax.scan
    real_time = time.time

    class _PendingOutput:
        def __init__(self) -> None:
            self.ready = False

        def block_until_ready(self) -> object:
            self.ready = True
            return self

    pending_outputs: list[_PendingOutput] = []

    def recording_scan(*args: object, **kwargs: object) -> object:
        final_state, outputs = real_scan(*args, **kwargs)
        output_values = list(outputs)
        pending = _PendingOutput()
        pending_outputs.append(pending)
        output_values[3] = pending
        return final_state, tuple(output_values)

    def clock() -> float:
        if pending_outputs:
            assert pending_outputs[0].ready
        return real_time()

    monkeypatch.setattr(jax.lax, "scan", recording_scan)
    monkeypatch.setattr(module, "time", SimpleNamespace(time=clock))
    result = run_option_value_duration_from_arrays(
        learner,
        state,
        observations,
        option_indices,
        rewards,
        observations,
        discounts,
    )

    assert pending_outputs
    assert int(result.state.step_count) == steps
    assert bool(jnp.all(result.updates_applied))


def test_state_contract_rejects_zero_feature_dim() -> None:
    learner = OptionValueDurationLearner(2)
    zero_dim_state = learner.init(1).replace(
        weights=jnp.zeros((2, 2, 0), dtype=jnp.float32)
    )
    with pytest.raises(ValueError, match="feature_dim"):
        learner.predict_heads(zero_dim_state, jnp.zeros((0,), dtype=jnp.float32))


def test_array_runner_rejects_hostile_or_spoofed_observations_without_hooks() -> None:
    class _HostileObs:
        shape_reads = 0
        conversions = 0

        @property
        def shape(self) -> tuple[int, ...]:
            type(self).shape_reads += 1
            raise AssertionError("shape property must not run")

        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            type(self).conversions += 1
            raise AssertionError("array conversion hook must not run")

    learner = OptionValueDurationLearner(2)
    state = learner.init(2)
    option_indices = jnp.zeros((2,), dtype=jnp.int32)
    rewards = jnp.zeros((2,), dtype=jnp.float32)
    next_observations = jnp.zeros((2, 2), dtype=jnp.float32)
    discounts = jnp.zeros((2,), dtype=jnp.float32)

    with pytest.raises(TypeError, match="observations must expose trusted array metadata"):
        run_option_value_duration_from_arrays(
            learner,
            state,
            _HostileObs(),
            option_indices,
            rewards,
            next_observations,
            discounts,
        )
    assert _HostileObs.shape_reads == 0
    assert _HostileObs.conversions == 0


def test_predict_and_update_preserve_finite_cancelling_feature_dots() -> None:
    learner = OptionValueDurationLearner(
        1,
        OptionValueDurationConfig(reward_step_size=0.5, duration_step_size=0.5),
    )
    weights = jnp.array(
        [[[2.0e38, -2.0e38, 3.0], [2.0e38, -2.0e38, 4.0]]],
        dtype=jnp.float32,
    )
    state = learner.init(3).replace(weights=weights)
    obs = jnp.array([2.0, 2.0, 1.0], dtype=jnp.float32)
    next_obs = jnp.array([2.0, 2.0, 2.0], dtype=jnp.float32)

    heads = learner.predict_heads(state, obs)
    chex.assert_trees_all_close(heads, jnp.array([[3.0, 4.0]], dtype=jnp.float32))

    result = learner.update(
        state,
        obs,
        jnp.array(0, dtype=jnp.int32),
        jnp.array(1.0, dtype=jnp.float32),
        next_obs,
        jnp.array(0.5, dtype=jnp.float32),
    )
    assert bool(result.update_applied)
    assert bool(jnp.all(result.head_updates_applied))
    chex.assert_trees_all_close(
        result.predictions, jnp.array([3.0, 4.0], dtype=jnp.float32)
    )
    chex.assert_trees_all_close(
        result.next_predictions, jnp.array([6.0, 8.0], dtype=jnp.float32)
    )


def test_update_rescales_three_factor_weight_step_on_intermediate_overflow_or_underflow() -> None:
    high_lr_learner = OptionValueDurationLearner(
        1,
        OptionValueDurationConfig(reward_step_size=100.0, duration_step_size=0.1),
    )
    state = high_lr_learner.init(2)
    obs = jnp.array([1.0e-5, 0.0], dtype=jnp.float32)
    overflow_step = high_lr_learner.update(
        state,
        obs,
        jnp.array(0, dtype=jnp.int32),
        jnp.array(2.0e37, dtype=jnp.float32),
        obs,
        jnp.array(0.0, dtype=jnp.float32),
    )
    assert bool(overflow_step.update_applied)
    assert bool(jnp.all(overflow_step.head_updates_applied))
    chex.assert_trees_all_close(
        overflow_step.state.weights[0, 0],
        jnp.array([2.0e34, 0.0], dtype=jnp.float32),
        rtol=1e-6,
    )

    low_lr_learner = OptionValueDurationLearner(
        1,
        OptionValueDurationConfig(reward_step_size=1.0e-25, duration_step_size=1.0e-25),
    )
    large_obs = jnp.array([1.0e35], dtype=jnp.float32)
    underflow_step = low_lr_learner.update(
        low_lr_learner.init(1),
        large_obs,
        jnp.array(0, dtype=jnp.int32),
        jnp.array(1.0e-25, dtype=jnp.float32),
        large_obs,
        jnp.array(0.0, dtype=jnp.float32),
    )
    assert bool(underflow_step.update_applied)
    assert float(underflow_step.state.weights[0, 0, 0]) > 0.0
    chex.assert_trees_all_close(
        underflow_step.state.weights[0, 0, 0],
        jnp.float32(1.0e-15),
        rtol=1e-5,
    )


def test_update_rescales_three_factor_step_when_intermediate_is_subnormal() -> None:
    """A subnormal ``step * td_error`` must not quantize the weight step.

    ``step`` and the reward TD error are both ``(1 + 2**-12) * 2**-70``, so
    their exact product is ``(1 + 2**-11 + 2**-24) * 2**-140`` -- subnormal,
    where the spacing is ``2**-149`` and the product rounds to ``2**-140``,
    dropping the ``2**-11`` relative term.  Multiplied by the ``2**127``
    observation that lost term is a ~0.05% error in the applied weight step,
    far above float32 rounding.  Rescaling by exponents before multiplying
    keeps it.
    """
    factor = (1.0 + 2.0**-12) * 2.0**-70
    learner = OptionValueDurationLearner(
        1,
        OptionValueDurationConfig(reward_step_size=factor, duration_step_size=0.1),
    )
    obs = jnp.array([2.0**127], dtype=jnp.float32)
    result = learner.update(
        learner.init(1),
        obs,
        jnp.array(0, dtype=jnp.int32),
        jnp.array(factor, dtype=jnp.float32),
        obs,
        jnp.array(0.0, dtype=jnp.float32),
    )
    assert bool(result.update_applied)
    assert bool(jnp.all(result.head_updates_applied))
    chex.assert_trees_all_close(
        result.state.weights[0, 0, 0],
        jnp.float32((1.0 + 2.0**-11) * 2.0**-13),
        rtol=1e-6,
    )
