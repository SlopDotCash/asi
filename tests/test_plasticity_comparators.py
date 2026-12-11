"""Mechanism, reduction, resource, and protocol tests for plasticity comparators."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from alberta_framework.benchmarks.plasticity_comparators import (
    PAPER_REVISIONS,
    ComparatorProtocol,
    adamo_update,
    bounded_elastic_mask,
    churn_loss,
    deep_fourier_features,
    effective_rank,
    intentional_td_step_size,
    intentional_trace_step_size,
    interval_dropout,
    isometry_gradient,
    isometry_penalty,
    l2_er_objective,
    nap_project,
    noise_curvature_critical_step_size,
    noise_curvature_step_size,
    ntk_threshold_rank,
    persistent_array_bytes,
    protocol,
    smooth_leaky,
    utility_scaled_pull,
)


def test_protocols_pin_sources_and_are_permanently_nonpromoting() -> None:
    assert len(PAPER_REVISIONS) == 11
    for name, paper in PAPER_REVISIONS.items():
        record = protocol(name, persistent_bytes=8, environment_or_data_steps=4, model_queries=2)
        assert record.paper == paper
        assert record.development_only is True
        assert record.scientific_promotion_allowed is False
        assert record.matched_axes == ("seed", "updates", "observations", "example_order")


def test_l2_er_rank_and_mechanism_off_reduction() -> None:
    identity = jnp.eye(3)
    collapsed = jnp.ones((3, 3))
    assert np.isclose(float(effective_rank(identity)), 3.0)
    assert np.isclose(float(effective_rank(collapsed)), 1.0, atol=1e-5)
    loss = jnp.asarray(2.0)
    off = l2_er_objective(loss, (identity,), (identity,), l2_strength=0, rank_strength=0)
    assert float(off) == 2.0


def test_adamo_moments_exclude_isometry_and_off_matches_adam() -> None:
    weights = jnp.asarray([[2.0, 0.0], [0.0, 1.0]])
    gradient = jnp.ones_like(weights)
    zeros = jnp.zeros_like(weights)
    updated, moment, variance = adamo_update(
        weights,
        gradient,
        zeros,
        zeros,
        step=1,
        learning_rate=0.01,
        isometry_strength=0.0,
    )
    assert jnp.allclose(moment, 0.1 * gradient)
    assert jnp.allclose(variance, 0.001 * gradient)
    assert jnp.all(updated < weights + 1e-6)
    assert jnp.allclose(isometry_gradient(jnp.eye(2)), 0)
    assert float(isometry_penalty(jnp.eye(2))) == 0


def test_intentional_update_equations_and_trace_reduction() -> None:
    gradient = jnp.asarray([3.0, 4.0])
    assert np.isclose(float(intentional_td_step_size(gradient, intended_fraction=0.5)), 0.02)
    trace = intentional_trace_step_size(
        gradient,
        jnp.ones_like(gradient),
        intended_fraction=0.5,
        discounted_gradient_energy=jnp.asarray(25.0),
    )
    assert np.isclose(float(trace), 0.02)


def test_bounded_elastic_growth_and_pruning_preserve_peak_shape() -> None:
    active = jnp.asarray([True, True, False, False])
    changed = bounded_elastic_mask(active, jnp.asarray([0.1, 0.9, 0.0, 0.0]), grow=1, prune=1)
    assert changed.shape == active.shape
    assert changed.tolist() == [False, True, True, False]
    assert bounded_elastic_mask(active, jnp.ones(4), grow=0, prune=0).tolist() == active.tolist()


def test_utility_pull_reductions() -> None:
    weights = jnp.asarray([2.0, 2.0])
    initial = jnp.asarray([0.0, 0.0])
    utility = jnp.asarray([0.0, 1.0])
    assert jnp.array_equal(utility_scaled_pull(weights, initial, utility, strength=0), weights)
    assert jnp.array_equal(
        utility_scaled_pull(weights, initial, utility, strength=0.5, mode="utility"),
        jnp.asarray([1.0, 2.0]),
    )
    assert jnp.array_equal(
        utility_scaled_pull(weights, initial, utility, strength=0.5, mode="hard_reset"),
        jnp.asarray([0.0, 2.0]),
    )
    assert jnp.array_equal(
        utility_scaled_pull(weights, initial, utility, strength=0, mode="hard_reset"),
        weights,
    )
    assert jnp.array_equal(
        utility_scaled_pull(weights, initial, utility, strength=0.5, mode="l2_init"),
        jnp.ones(2),
    )


def test_nap_projection_and_off_reduction() -> None:
    weights = jnp.asarray([3.0, 4.0])
    assert jnp.array_equal(nap_project(weights, initial_norm=2.0, enabled=False), weights)
    assert np.isclose(float(jnp.linalg.norm(nap_project(weights, initial_norm=2.0))), 2.0)


def test_nap_projection_preserves_radius_when_direct_norm_overflows() -> None:
    weights = jnp.asarray([1.5e19, 1.5e19], dtype=jnp.float32)
    assert bool(jnp.all(jnp.isfinite(weights)))
    assert bool(jnp.isinf(jnp.linalg.norm(weights)))

    projected = nap_project(weights, initial_norm=3.0)

    assert projected.dtype == weights.dtype
    assert bool(jnp.all(jnp.isfinite(projected)))
    assert np.linalg.norm(np.asarray(projected, dtype=np.float64)) == pytest.approx(
        3.0,
        rel=1e-6,
    )


def test_nap_projection_preserves_radius_when_reciprocal_underflows() -> None:
    weights = jnp.asarray([3.0e38], dtype=jnp.float32)
    wide_norm = np.linalg.norm(np.asarray(weights, dtype=np.float64))
    assert np.isfinite(wide_norm)
    norm = jnp.asarray(wide_norm, dtype=jnp.float32)
    assert bool(jnp.isfinite(norm))
    assert float(jnp.asarray(3.0, dtype=jnp.float32) / norm) == 0.0

    projected = nap_project(weights, initial_norm=3.0)

    assert np.linalg.norm(np.asarray(projected, dtype=np.float64)) == pytest.approx(
        3.0,
        rel=1e-6,
    )


def test_nap_projection_preserves_radius_when_normalization_overflows() -> None:
    weights = jnp.asarray([1.0e-18], dtype=jnp.float32)
    target_norm = 3.0e38
    norm = jnp.linalg.norm(weights)
    assert bool(jnp.isfinite(norm) & (norm > 0))
    assert bool(jnp.isinf(jnp.asarray(target_norm, dtype=weights.dtype) / norm))

    eager = nap_project(weights, initial_norm=target_norm)
    compiled = jax.jit(lambda value: nap_project(value, initial_norm=target_norm))(weights)

    for projected in (eager, compiled):
        assert bool(jnp.all(jnp.isfinite(projected)))
        assert np.linalg.norm(np.asarray(projected, dtype=np.float64)) == pytest.approx(
            target_norm,
            rel=1e-6,
        )


def test_nap_projection_preserves_radius_when_direct_multiply_overflows() -> None:
    weights = jnp.asarray([100.0], dtype=jnp.float32)
    target_norm = float(np.finfo(np.float32).max)
    norm = jnp.linalg.norm(weights)
    normalization = jnp.asarray(target_norm, dtype=weights.dtype) / norm
    assert bool(jnp.isfinite(normalization))
    assert bool(jnp.isinf(weights[0] * normalization))

    eager = nap_project(weights, initial_norm=target_norm)
    compiled = jax.jit(lambda value: nap_project(value, initial_norm=target_norm))(weights)

    for projected in (eager, compiled):
        assert bool(jnp.all(jnp.isfinite(projected)))
        assert float(projected[0]) == target_norm


def test_nap_projection_preserves_radius_when_direct_norm_underflows() -> None:
    weights = jnp.asarray([1.0e-30, 1.0e-30], dtype=jnp.float32)
    assert bool(jnp.any(weights != 0))
    assert float(jnp.linalg.norm(weights)) == 0.0

    eager = nap_project(weights, initial_norm=3.0)
    compiled = jax.jit(lambda value: nap_project(value, initial_norm=3.0))(weights)

    for projected in (eager, compiled):
        assert np.linalg.norm(np.asarray(projected, dtype=np.float64)) == pytest.approx(
            3.0,
            rel=1e-6,
        )
    assert bool(jnp.all(nap_project(weights, initial_norm=0.0) == 0))


def test_nap_projection_uses_wide_accumulation_for_large_low_precision_array() -> None:
    weights = jnp.ones((262_144,), dtype=jnp.float16)
    assert bool(jnp.isinf(jnp.linalg.norm(weights)))

    projected = nap_project(weights, initial_norm=3.0)

    assert projected.dtype == weights.dtype
    assert bool(jnp.all(jnp.isfinite(projected)))
    assert np.linalg.norm(np.asarray(projected, dtype=np.float64)) == pytest.approx(
        3.0,
        rel=1e-3,
    )


def test_nap_projection_uses_wide_direct_norm_for_low_precision_array() -> None:
    weights = jnp.asarray([0.001, 0.001], dtype=jnp.float16)
    assert bool(jnp.isfinite(jnp.linalg.norm(weights)))

    eager = nap_project(weights, initial_norm=1.0)
    compiled = jax.jit(lambda value: nap_project(value, initial_norm=1.0))(weights)

    for projected in (eager, compiled):
        assert projected.dtype == weights.dtype
        assert np.linalg.norm(np.asarray(projected, dtype=np.float64)) == pytest.approx(
            1.0,
            rel=2e-3,
        )


def test_c_chain_churn_loss_and_off_reduction() -> None:
    before = jnp.asarray([1.0, 2.0])
    after = jnp.asarray([2.0, 4.0])
    assert float(churn_loss(before, after, strength=0)) == 0
    assert np.isclose(float(churn_loss(before, after, strength=1)), 1.25)
    assert int(ntk_threshold_rank(jnp.eye(3), threshold=0.66)) == 2


def _scaled_square_sum(delta: np.ndarray, scale: np.float32) -> np.float32:
    total = np.float32(0.0)
    for value in np.asarray(delta, dtype=np.float32).reshape(-1):
        with np.errstate(over="ignore"):
            square = value * value
            ordinary = scale * square
            value_mantissa, value_exponent = np.frexp(value)
            scale_mantissa, scale_exponent = np.frexp(scale)
            recovered = np.ldexp(
                scale_mantissa * value_mantissa * value_mantissa,
                int(scale_exponent) + 2 * int(value_exponent),
            )
        piece = ordinary if np.isfinite(square) or not np.isfinite(recovered) else recovered
        total = np.float32(total + np.float32(piece))
    return total


def test_churn_loss_keeps_direct_square_for_modest_predictions() -> None:
    before = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    after = jnp.asarray([2.0, 4.0], dtype=jnp.float32)
    loss = churn_loss(before, after, strength=1.0)
    assert loss.dtype == jnp.float32
    assert float(loss) == float(np.float32(1.25))


@pytest.mark.parametrize("sign", [np.float32(1.0), np.float32(-1.0)])
def test_churn_loss_keeps_representable_square(sign: np.float32) -> None:
    """Half a mean square stays finite when a component square overflows."""
    before = jnp.zeros((1,), dtype=jnp.float32)
    after = jnp.asarray([sign * np.float32(2.0e19)], dtype=jnp.float32)
    expected = _scaled_square_sum(np.asarray([sign * np.float32(2.0e19)]), np.float32(0.5))
    with np.errstate(over="ignore"):
        raw_square = np.float32(2.0e19) * np.float32(2.0e19)
    assert not np.isfinite(raw_square)
    assert np.isfinite(expected)

    loss = churn_loss(before, after, strength=1.0)
    compiled = jax.jit(lambda left, right: churn_loss(left, right, strength=1.0))(before, after)
    assert float(np.asarray(loss)) == float(expected)
    assert float(np.asarray(compiled)) == float(expected)


def test_churn_loss_rejects_unrepresentable_square() -> None:
    before = jnp.zeros((1,), dtype=jnp.float32)
    after = jnp.asarray([np.float32(1.0e20)], dtype=jnp.float32)
    with pytest.raises(ValueError, match="churn loss"):
        churn_loss(before, after, strength=1.0)


def test_ntk_threshold_rank_never_exceeds_singular_dimension() -> None:
    mat = jr.normal(jr.key(0), (20, 20), dtype=jnp.float32)
    rank = int(ntk_threshold_rank(mat, threshold=1.0))
    assert 1 <= rank <= 20
    assert int(ntk_threshold_rank(jnp.zeros((10, 10), dtype=jnp.float32), threshold=1.0)) == 0


def test_low_cost_activation_and_feature_controls() -> None:
    value = jnp.asarray([-2.0, 0.0, 2.0])
    assert jnp.allclose(smooth_leaky(value, alpha=1, power=3, curvature=5), value)
    assert jnp.array_equal(
        interval_dropout(value, jr.key(0), relu_probability=1), jnp.maximum(value, 0)
    )
    assert jnp.array_equal(
        interval_dropout(value, jr.key(0), relu_probability=0.5, training=False),
        0.5 * value,
    )
    features = deep_fourier_features(value)
    assert features.shape == (6,)
    assert jnp.array_equal(deep_fourier_features(value, enabled=False), value)


def test_noise_curvature_scheduler_and_off_reduction() -> None:
    bound = noise_curvature_critical_step_size(
        batch_size=2,
        squared_gradient_mean=4.0,
        per_sample_gradient_variance=2.0,
        normalized_curvature_variance=0.5,
        safety_margin=0.0,
    )
    assert bound == 2.0
    no_noise_bound = noise_curvature_critical_step_size(
        batch_size=1,
        squared_gradient_mean=1.0,
        per_sample_gradient_variance=0.0,
        normalized_curvature_variance=0.0,
    )
    assert no_noise_bound == float("inf")
    assert noise_curvature_step_size(
        0.1,
        effective_step_size=0.01,
        safe_bound=no_noise_bound,
        early_training=False,
    ) == 0.1


def test_noise_curvature_step_size_rejects_warming_overflow() -> None:
    """A finite input may still overflow when Algorithm 1 warms it."""
    with pytest.raises(ValueError, match="adjusted step size overflowed"):
        noise_curvature_step_size(
            float(np.finfo(np.float64).max),
            effective_step_size=0.0,
            safe_bound=1.0,
            early_training=True,
        )
    assert noise_curvature_step_size(
        0.1,
        effective_step_size=0.2,
        safe_bound=0.15,
        early_training=False,
    ) == pytest.approx(0.099)
    assert noise_curvature_step_size(
        0.1,
        effective_step_size=0.2,
        safe_bound=0.15,
        early_training=False,
        enabled=False,
    ) == 0.1
    with pytest.raises(ValueError, match="adjusted step size overflowed"):
        noise_curvature_step_size(
            float(np.finfo(np.float64).max),
            effective_step_size=0.0,
            safe_bound=1.0,
            early_training=True,
        )


def test_exact_resource_accounting_and_hostile_protocol_scalars() -> None:
    assert persistent_array_bytes(np.zeros((2,), np.float32), np.zeros((3,), np.int32)) == 20

    class HostileInt(int):
        pass

    with pytest.raises(ValueError, match="persistent_bytes"):
        protocol("nap", persistent_bytes=HostileInt(1))
    with pytest.raises(ValueError, match="strength"):
        utility_scaled_pull(jnp.ones(1), jnp.zeros(1), jnp.zeros(1), strength=True)
    with pytest.raises(ValueError, match="arrays"):
        persistent_array_bytes([1.0, 2.0])  # type: ignore[arg-type]


def test_protocol_and_formula_boundaries_fail_before_dispatch() -> None:
    class HostileValue:
        def __eq__(self, other: object) -> bool:
            del other
            raise AssertionError("hostile equality must not run")

        def __jax_array__(self) -> object:
            raise AssertionError("hostile JAX conversion must not run")

    with pytest.raises(ValueError, match="signed-int32"):
        protocol("nap", environment_or_data_steps=2**31)
    with pytest.raises(ValueError, match="bounded string"):
        ComparatorProtocol(
            name="x" * 4097,
            paper="paper",
            adaptation="adaptation",
            mechanism_off="off",
            persistent_bytes=0,
            environment_or_data_steps=0,
            model_queries=0,
            timing_telemetry_seconds=0.0,
        )
    with pytest.raises(ValueError, match="matched_axes"):
        ComparatorProtocol(
            name="nap",
            paper="paper",
            adaptation="adaptation",
            mechanism_off="off",
            persistent_bytes=0,
            environment_or_data_steps=0,
            model_queries=0,
            timing_telemetry_seconds=0.0,
            matched_axes=(HostileValue(), "updates", "observations", "example_order"),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="timing_telemetry_seconds"):
        protocol("nap", timing_telemetry_seconds=10**10_000)
    with pytest.raises(TypeError):
        PAPER_REVISIONS["nap"] = "mutated"  # type: ignore[index]
    with pytest.raises(ValueError, match="finite"):
        effective_rank(jnp.asarray([[float("nan")]], dtype=jnp.float32))
    with pytest.raises(ValueError, match="floating array"):
        isometry_gradient(jnp.ones((2, 2), dtype=jnp.int32))
    with pytest.raises(ValueError, match="exact tuples"):
        l2_er_objective(  # type: ignore[arg-type]
            jnp.asarray(0.0),
            [jnp.ones(1)],
            (jnp.ones((1, 1)),),
            l2_strength=0.0,
            rank_strength=0.0,
        )
    with pytest.raises(ValueError, match="utility pull mode"):
        utility_scaled_pull(
            jnp.ones(1),
            jnp.zeros(1),
            jnp.zeros(1),
            strength=0,
            mode=HostileValue(),  # type: ignore[arg-type]
        )

    class HostileArrayIdentity:
        calls = 0

        @property
        def __class__(self) -> type[object]:
            self.calls += 1
            raise AssertionError("hostile __class__ must not run")

    hostile_array = HostileArrayIdentity()
    with pytest.raises(ValueError, match="arrays"):
        persistent_array_bytes(hostile_array)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="active"):
        bounded_elastic_mask(hostile_array, np.ones(1), grow=0, prune=0)  # type: ignore[arg-type]
    assert hostile_array.calls == 0

    with pytest.raises(ValueError, match="element limit"):
        bounded_elastic_mask(
            np.zeros(1_000_001, dtype=np.bool_),
            np.zeros(1_000_001, dtype=np.float32),
            grow=0,
            prune=0,
        )


def test_jitted_pure_kernel_matches_eager_without_partial_state() -> None:
    eager = isometry_gradient(jnp.eye(3, dtype=jnp.float32))
    compiled = jax.jit(isometry_gradient)(jnp.eye(3, dtype=jnp.float32))
    np.testing.assert_array_equal(compiled, eager)

    overflowing = jnp.full((2, 2), 1e30, dtype=jnp.float32)
    with pytest.raises(ValueError, match="finite"):
        isometry_gradient(overflowing)
    assert bool(jnp.all(jnp.isnan(jax.jit(isometry_gradient)(overflowing))))

    updated = jax.jit(
        lambda weights: adamo_update(
            weights,
            jnp.ones_like(weights),
            jnp.zeros_like(weights),
            jnp.zeros_like(weights),
            step=1,
            learning_rate=0.01,
            isometry_strength=1.0,
        )
    )(overflowing)
    assert all(bool(jnp.all(jnp.isnan(value))) for value in updated)
    with pytest.raises(ValueError, match="Threefry"):
        interval_dropout(jnp.ones(1), jnp.asarray([0, 0], dtype=jnp.uint32), relu_probability=1)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("arm", ["smooth_leaky", "smooth_leaky_off"])
def test_smooth_leaky_training_gradient_is_finite_in_saturation_tails(
    compiled: bool, arm: str,
) -> None:
    from alberta_framework.benchmarks.low_cost_controls_ipmnist import _activate

    values = jnp.asarray([-60.0, -2.0, 0.0, 2.0, 60.0], dtype=jnp.float32)
    gradient = jax.grad(lambda x: jnp.sum(_activate(arm, x, jr.key(0), True)))
    if compiled:
        gradient = jax.jit(gradient)
    derivatives = gradient(values)
    assert bool(jnp.all(jnp.isfinite(derivatives)))
    expected_tails = jnp.asarray([1.0, 1.0] if arm.endswith("_off") else [0.1, 1.0])
    np.testing.assert_allclose(derivatives[jnp.asarray([0, 4])], expected_tails, rtol=1e-6)
    if arm.endswith("_off"):
        np.testing.assert_array_equal(derivatives, jnp.ones_like(values))


def test_comparator_protocol_is_bound_to_predeclared_provenance() -> None:
    for name in PAPER_REVISIONS:
        record = protocol(name, persistent_bytes=8)
        assert ComparatorProtocol(
            name=record.name,
            paper=record.paper,
            adaptation=record.adaptation,
            mechanism_off=record.mechanism_off,
            persistent_bytes=record.persistent_bytes,
            environment_or_data_steps=record.environment_or_data_steps,
            model_queries=record.model_queries,
            timing_telemetry_seconds=record.timing_telemetry_seconds,
        ) == record
    nap = protocol("nap")
    base = {
        "name": nap.name,
        "paper": nap.paper,
        "adaptation": nap.adaptation,
        "mechanism_off": nap.mechanism_off,
        "persistent_bytes": 0,
        "environment_or_data_steps": 0,
        "model_queries": 0,
        "timing_telemetry_seconds": 0.0,
    }
    for forged in (
        {**base, "name": "not_a_comparator"},
        {**base, "paper": "arXiv:0000.00000v1"},
        {**base, "paper": PAPER_REVISIONS["adamo"]},
        {**base, "adaptation": "no adaptation; exact paper reproduction"},
        {**base, "mechanism_off": "mechanism cannot be turned off"},
    ):
        with pytest.raises(ValueError, match="predeclared|unknown plasticity comparator"):
            ComparatorProtocol(**forged)
