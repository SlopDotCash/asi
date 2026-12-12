from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.core.adamo import (
    ADAMO_PROTOCOL,
    AdamO,
    AdamOConfig,
    AdamOState,
    AdamOUpdate,
    gram_working_bytes,
    isometry_gradient,
    isometry_penalty,
    state_persistent_bytes,
)
from alberta_framework.core.baseline_optimizers import Adam


@pytest.mark.parametrize("shape", [(4, 2), (2, 4), (3, 3)])
def test_penalty_matches_singular_value_definition(shape: tuple[int, int]) -> None:
    weight = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) / 10.0
    singular_values = jnp.linalg.svd(weight, compute_uv=False)
    expected = jnp.sum(jnp.square(jnp.square(singular_values) - 1.0))
    np.testing.assert_allclose(isometry_penalty(weight), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("shape", [(4, 2), (2, 4), (3, 3)])
def test_closed_form_gradient_matches_autodiff(shape: tuple[int, int]) -> None:
    weight = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) / 7.0
    expected = jax.grad(isometry_penalty)(weight)
    np.testing.assert_allclose(isometry_gradient(weight), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "weight",
    [
        jnp.full((2, 2), jnp.finfo(jnp.float32).max),
        jnp.asarray([[jnp.nan]], dtype=jnp.float32),
    ],
)
def test_penalty_preserves_invalidity_in_eager_and_traced_calls(weight: jax.Array) -> None:
    with pytest.raises(ValueError, match="isometry penalty must be finite"):
        isometry_penalty(weight)

    traced = jax.jit(isometry_penalty)(weight)
    assert bool(jnp.isnan(traced))
    assert float(traced) != 0.0


@pytest.mark.parametrize("shape", [(2, 2), (2, 3)])
def test_gradient_preserves_invalidity_in_eager_and_traced_calls(
    shape: tuple[int, int],
) -> None:
    weight = jnp.full(shape, jnp.finfo(jnp.float32).max)
    with pytest.raises(ValueError, match="isometry gradient must be finite"):
        isometry_gradient(weight)

    traced = jax.jit(isometry_gradient)(weight)
    assert bool(jnp.all(jnp.isnan(traced)))


def test_zero_strength_reduces_exactly_to_adam_task_step() -> None:
    config = AdamOConfig(
        step_size=1e-3, beta1=0.9, beta2=0.99, eps=1e-8, isometry_strength=0.0
    )
    optimizer = AdamO(config)
    adam = Adam(step_size=1e-3, beta1=0.9, beta2=0.99, eps=1e-8)
    weight = jnp.asarray([[0.2, -0.1], [0.4, 0.3]], dtype=jnp.float32)
    gradient = jnp.asarray([[0.5, -0.2], [0.1, 0.7]], dtype=jnp.float32)
    result = optimizer.update_from_gradient_checked(
        optimizer.init_for_shape(weight.shape), gradient, weight, regularize=True
    )
    adam_result = adam.update_from_gradient_checked(
        adam.init_for_shape(weight.shape), gradient, param=weight
    )
    np.testing.assert_array_equal(result.step, adam_result.step)
    np.testing.assert_array_equal(result.new_state.m, adam_result.new_state.m)
    np.testing.assert_array_equal(result.new_state.v, adam_result.new_state.v)


def test_isometry_gradient_is_decoupled_from_moments() -> None:
    weight = jnp.asarray([[2.0, 0.0], [0.0, 0.5]], dtype=jnp.float32)
    gradient = jnp.ones_like(weight)
    off = AdamO(AdamOConfig(isometry_strength=0.0))
    on = AdamO(AdamOConfig(isometry_strength=1e-3))
    off_result = off.update_from_gradient_checked(
        off.init_for_shape(weight.shape), gradient, weight, regularize=True
    )
    on_result = on.update_from_gradient_checked(
        on.init_for_shape(weight.shape), gradient, weight, regularize=True
    )
    np.testing.assert_array_equal(off_result.new_state.m, on_result.new_state.m)
    np.testing.assert_array_equal(off_result.new_state.v, on_result.new_state.v)
    np.testing.assert_array_equal(
        on_result.isometry_step,
        on.config.isometry_step_size * on.config.isometry_strength * isometry_gradient(weight),
    )
    np.testing.assert_allclose(
        on_result.step - off_result.step, on_result.isometry_step, atol=4e-12
    )


def test_bias_leaf_is_never_regularized() -> None:
    optimizer = AdamO(AdamOConfig(isometry_strength=1.0))
    bias = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    result = optimizer.update_from_gradient_checked(
        optimizer.init_for_shape(bias.shape), jnp.ones_like(bias), bias, regularize=False
    )
    np.testing.assert_array_equal(result.isometry_step, jnp.zeros_like(bias))


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "weight",
    [
        jnp.full((2, 2), jnp.finfo(jnp.float32).max),
        jnp.asarray([[jnp.nan, 0.0], [0.0, 1.0]], dtype=jnp.float32),
        jnp.asarray([[jnp.inf, 0.0], [0.0, 1.0]], dtype=jnp.float32),
    ],
)
@pytest.mark.parametrize(
    ("isometry_step_size", "isometry_strength"),
    [
        (1e-4, 1.0),
        (1e-30, 1e-20),
        (1e20, 1e20),
    ],
)
def test_nonfinite_candidate_fails_closed(
    compiled: bool,
    weight: jax.Array,
    isometry_step_size: float,
    isometry_strength: float,
) -> None:
    optimizer = AdamO(
        AdamOConfig(
            isometry_step_size=isometry_step_size,
            isometry_strength=isometry_strength,
        )
    )
    state = optimizer.init_for_shape(weight.shape)

    def update(s: AdamOState, g: jax.Array, w: jax.Array) -> AdamOUpdate:
        return optimizer.update_from_gradient_checked(s, g, w, regularize=True)

    if compiled:
        update = jax.jit(update)
    with jax.disable_jit(not compiled):
        result = update(state, jnp.ones_like(weight), weight)

    assert not bool(result.update_applied)
    np.testing.assert_array_equal(result.step, jnp.zeros_like(weight))
    np.testing.assert_array_equal(result.task_step, jnp.zeros_like(weight))
    np.testing.assert_array_equal(result.isometry_step, jnp.zeros_like(weight))
    np.testing.assert_array_equal(result.new_state.m, state.m)
    np.testing.assert_array_equal(result.new_state.v, state.v)
    np.testing.assert_array_equal(result.new_state.t, state.t)


def test_resource_accounting_names_state_and_gram() -> None:
    state = AdamO().init_for_shape((3, 5))
    assert state_persistent_bytes(state) == (2 * 15 + 5) * 4
    assert gram_working_bytes((3, 5)) == 3 * 3 * 4
    with pytest.raises(ValueError, match="256 MiB"):
        gram_working_bytes((10_000, 10_000))


def test_hostile_arrays_state_and_protocol_fail_before_dispatch() -> None:
    class HostileArray:
        def __jax_array__(self) -> object:
            raise AssertionError("hostile conversion must not run")

    with pytest.raises(ValueError, match="exact NumPy or JAX"):
        isometry_gradient(HostileArray())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ADAMO_PROTOCOL["development_only"] = False  # type: ignore[index]

    optimizer = AdamO()
    weight = jnp.eye(2, dtype=jnp.float32)
    state = optimizer.init_for_shape(weight.shape)
    corrupt = state.replace(v=jnp.zeros(3, dtype=jnp.float32))
    with pytest.raises(ValueError, match="shapes"):
        optimizer.update_from_gradient_checked(
            corrupt, jnp.ones_like(weight), weight, regularize=True
        )


def test_resource_accounting_rejects_hostile_outer_objects_without_hooks() -> None:
    class HostileShape:
        def __len__(self) -> int:
            raise AssertionError("shape hook must not run")

    class HostileState:
        def __getattribute__(self, name: str) -> object:
            raise AssertionError(f"state hook must not run: {name}")

    with pytest.raises(TypeError, match="exact tuple"):
        gram_working_bytes(HostileShape())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="exact AdamParamState"):
        state_persistent_bytes(HostileState())  # type: ignore[arg-type]


def test_update_is_jittable() -> None:
    optimizer = AdamO(AdamOConfig(isometry_strength=1e-3))
    weight = jnp.eye(2, dtype=jnp.float32)
    state = optimizer.init_for_shape(weight.shape)
    result = jax.jit(optimizer.update_from_gradient_checked, static_argnames="regularize")(
        state, jnp.ones_like(weight), weight, regularize=True
    )
    assert bool(result.update_applied)


def test_screening_inert_arm_reduces_to_adamw() -> None:
    from alberta_framework.benchmarks.ipmnist_screening import (
        _make_adamo_raw_learner,
        _make_adamw_learner,
        screening_spec,
    )

    params = {
        "w1": jnp.asarray([[0.2, -0.1], [0.4, 0.3]], dtype=jnp.float32),
        "b1": jnp.asarray([0.1, -0.2], dtype=jnp.float32),
    }
    grads = {name: jnp.ones_like(value) for name, value in params.items()}
    inert = screening_spec("adamo_inert")
    control = screening_spec("adamw_control")
    inert_init, inert_step = _make_adamo_raw_learner(inert.hyperparameters)
    control_init, control_step = _make_adamw_learner(control.hyperparameters)
    key = jax.random.key(0)
    inert_params, inert_state = inert_step(params, inert_init(params), grads, key)
    control_result = control_step(params, control_init(params), grads, key)
    control_params, control_state = control_result
    for name in params:
        np.testing.assert_array_equal(inert_params[name], control_params[name])
        np.testing.assert_array_equal(inert_state[name].m, control_state[name].m)
        np.testing.assert_array_equal(inert_state[name].v, control_state[name].v)


def test_active_arm_runs_through_screening_runner() -> None:
    from alberta_framework.benchmarks.ipmnist_screening import (
        run_screening_config,
        screening_spec,
    )
    from alberta_framework.benchmarks.upgd_ipmnist import IPMNISTConfig

    data_x = np.linspace(-1.0, 1.0, 48, dtype=np.float32).reshape(12, 4)
    data_y = np.arange(12, dtype=np.int32) % 2
    config = IPMNISTConfig(
        n_tasks=2,
        task_length=3,
        input_dim=4,
        hidden1=3,
        hidden2=2,
        n_classes=2,
    )
    result = run_screening_config(
        data_x,
        data_y,
        screening_spec("adamo_l1e3"),
        seed=7,
        config=config,
    )

    assert result.config_name == "adamo_l1e3"
    assert result.base_learner == "adamw"
    assert result.per_task_accuracy.shape == (2,)
    assert np.all(np.isfinite(result.per_task_loss))


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_isometry_scale_underflow_keeps_representable_step(compiled, sign):
    optimizer = AdamO(AdamOConfig(
        isometry_step_size=1e-30, isometry_strength=1e-20,
    ))
    weight = jnp.asarray([[sign * 1e10]], dtype=jnp.float32)
    state = optimizer.init_for_shape(weight.shape)
    def update(s, w):
        return optimizer.update_from_gradient_checked(
            s, jnp.zeros_like(w), w, regularize=True,
        )
    if compiled:
        update = jax.jit(update)
    with jax.disable_jit(not compiled):
        result = update(state, weight)
    scale = optimizer.config.isometry_step_size * optimizer.config.isometry_strength
    expected = scale * np.asarray(isometry_gradient(weight), dtype=np.float64)
    assert bool(result.update_applied)
    assert abs(float(result.isometry_step[0, 0])) > 0
    np.testing.assert_allclose(result.isometry_step, expected, rtol=2e-6, atol=0)
    np.testing.assert_array_equal(result.new_state.m, state.m)
    np.testing.assert_array_equal(result.new_state.v, state.v)


@pytest.mark.parametrize("compiled", [False, True])
def test_overflowing_isometry_scale_preserves_stationary_zero(compiled):
    optimizer = AdamO(AdamOConfig(
        isometry_step_size=1e20, isometry_strength=1e20,
    ))
    weight = jnp.eye(2, dtype=jnp.float32)
    state = optimizer.init_for_shape(weight.shape)
    def update(s, w):
        return optimizer.update_from_gradient_checked(
            s, jnp.zeros_like(w), w, regularize=True,
        )
    if compiled:
        update = jax.jit(update)
    with jax.disable_jit(not compiled):
        result = update(state, weight)
    assert bool(result.update_applied)
    np.testing.assert_array_equal(result.isometry_step, jnp.zeros_like(weight))


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("offset", [0.0, 2.0**-23, 1.0])
def test_large_isometry_scale_checks_final_step_range(compiled, offset):
    optimizer = AdamO(AdamOConfig(isometry_step_size=1e20, isometry_strength=1e20))
    weight = jnp.asarray([[1.0 + offset]], dtype=jnp.float32)
    state = optimizer.init_for_shape(weight.shape)

    def update(s, w):
        return optimizer.update_from_gradient_checked(
            s, jnp.zeros_like(w), w, regularize=True,
        )

    if compiled:
        update = jax.jit(update)
    with jax.disable_jit(not compiled):
        result = update(state, weight)
    scale = optimizer.config.isometry_step_size * optimizer.config.isometry_strength
    expected = scale * np.asarray(isometry_gradient(weight), dtype=np.float64)
    if offset == 1.0:
        assert not bool(result.update_applied)
        np.testing.assert_array_equal(result.isometry_step, jnp.zeros_like(weight))
        np.testing.assert_array_equal(result.new_state.t, state.t)
    else:
        assert bool(result.update_applied)
        np.testing.assert_allclose(result.isometry_step, expected, rtol=2e-6, atol=0)


@pytest.mark.parametrize("compiled", [False, True])
def test_isometry_step_survives_raw_gradient_overflow(compiled):
    # The unscaled Gram gradient of a 1e19 weight overflows float32, but
    # scaled by 1e-50 the isometry step itself is about 4e7, well inside
    # float32. The update must not be rejected for the intermediate.
    from fractions import Fraction

    optimizer = AdamO(AdamOConfig(
        isometry_step_size=1e-30, isometry_strength=1e-20,
    ))
    weight = jnp.asarray([[1e19]], dtype=jnp.float32)
    state = optimizer.init_for_shape(weight.shape)

    def update(s, w):
        return optimizer.update_from_gradient_checked(
            s, jnp.zeros_like(w), w, regularize=True,
        )

    if compiled:
        update = jax.jit(update)
    with jax.disable_jit(not compiled):
        result = update(state, weight)
    exact_weight = Fraction(float(weight[0, 0]))
    expected = float(
        Fraction(optimizer.config.isometry_step_size)
        * Fraction(optimizer.config.isometry_strength)
        * 4
        * exact_weight
        * (exact_weight * exact_weight - 1)
    )
    assert bool(result.update_applied)
    np.testing.assert_allclose(result.isometry_step, [[expected]], rtol=2e-6, atol=0)


@pytest.mark.parametrize("compiled", [False, True])
def test_isometry_step_survives_raw_gradient_overflow_matrix(compiled):
    # Same intermediate overflow in matrix form: every entry of the raw
    # Gram gradient of a 1e14 all-ones weight overflows float32, while the
    # 1e-50-scaled step is about 1.6e-7 per entry.
    from fractions import Fraction

    optimizer = AdamO(AdamOConfig(
        isometry_step_size=1e-30, isometry_strength=1e-20,
    ))
    weight = jnp.full((2, 2), 1e14, dtype=jnp.float32)
    state = optimizer.init_for_shape(weight.shape)

    def update(s, w):
        return optimizer.update_from_gradient_checked(
            s, jnp.ones_like(w), w, regularize=True,
        )

    if compiled:
        update = jax.jit(update)
    with jax.disable_jit(not compiled):
        result = update(state, weight)
    exact_weight = Fraction(float(weight[0, 0]))
    expected = float(
        Fraction(optimizer.config.isometry_step_size)
        * Fraction(optimizer.config.isometry_strength)
        * 4
        * exact_weight
        * (4 * exact_weight * exact_weight - 1)
    )
    assert bool(result.update_applied)
    np.testing.assert_allclose(
        result.isometry_step, jnp.full((2, 2), expected), rtol=2e-6, atol=0
    )
