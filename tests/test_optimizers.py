"""Tests for LMS, IDBD, Autostep, and ObGD optimizers."""

import math
from collections.abc import Callable
from typing import NoReturn

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework import (
    IDBD,
    LMS,
    AdaptiveObGDBounding,
    Autostep,
    AutostepGTDLambda,
    ObGD,
    ObGDBounding,
    optimizer_from_config,
)
from alberta_framework.core.optimizers import AGCBounding, TDIDBD, AutoTDIDBD

_INT32_MAX = 2**31 - 1


class _HostileScalar:
    calls = 0

    def _explode(self) -> NoReturn:
        type(self).calls += 1
        raise AssertionError("hostile scalar hook executed")

    def __float__(self) -> float:
        self._explode()

    def __eq__(self, other: object) -> bool:
        self._explode()

    def __lt__(self, other: object) -> bool:
        self._explode()


@pytest.mark.parametrize(
    ("factory", "field"),
    [
        (lambda value: LMS(step_size=value), "step_size"),
        (lambda value: Autostep(initial_step_size=value), "initial_step_size"),
        (lambda value: Autostep(meta_step_size=value), "meta_step_size"),
        (lambda value: Autostep(tau=value), "tau"),
        (lambda value: ObGD(step_size=value), "step_size"),
        (lambda value: ObGD(kappa=value), "kappa"),
        (lambda value: ObGD(gamma=value), "gamma"),
        (lambda value: ObGD(lamda=value), "lamda"),
    ],
)
def test_optimizer_constructors_reject_hostile_scalars_without_hooks(
    factory: Callable[[object], object], field: str
) -> None:
    hostile = _HostileScalar()
    _HostileScalar.calls = 0
    with pytest.raises(ValueError, match=field):
        factory(hostile)
    assert _HostileScalar.calls == 0


def test_optimizer_constructors_accept_canonical_numpy_scalars() -> None:
    lms = LMS(step_size=np.float32(0.0))
    autostep = Autostep(
        initial_step_size=np.float64(0.01),
        meta_step_size=np.int32(0),
        tau=np.float32(2.0),
    )
    obgd = ObGD(
        step_size=np.float32(0.5),
        kappa=np.int32(0),
        gamma=np.float64(1.0),
        lamda=np.float32(0.0),
    )
    assert lms.init(1).step_size == 0.0
    assert autostep.init(1).tau == 2.0
    assert obgd.init(1).gamma == 1.0


class TestLMS:
    """Tests for the LMS optimizer."""

    def test_init_creates_correct_state(self):
        """LMS init should return state with specified step size."""
        optimizer = LMS(step_size=0.05)
        state = optimizer.init(feature_dim=10)

        assert state.step_size == pytest.approx(0.05)

    def test_update_computes_correct_delta(self, sample_observation):
        """LMS update should compute delta = alpha * error * x."""
        optimizer = LMS(step_size=0.1)
        state = optimizer.init(feature_dim=len(sample_observation))

        error = jnp.array(2.0)
        result = optimizer.update(state, error, sample_observation)

        expected_delta = 0.1 * 2.0 * sample_observation
        chex.assert_trees_all_close(result.weight_delta, expected_delta)
        assert result.bias_delta == pytest.approx(0.1 * 2.0)

    def test_state_unchanged_after_update(self):
        """LMS state should not change after update (fixed step-size)."""
        optimizer = LMS(step_size=0.01)
        state = optimizer.init(feature_dim=5)

        observation = jnp.ones(5)
        error = jnp.array(1.0)
        result = optimizer.update(state, error, observation)

        assert result.new_state.step_size == state.step_size

    @pytest.mark.parametrize("step_size", [float("nan"), float("inf"), -0.1, True, False])
    def test_rejects_illegal_step_size(self, step_size: object) -> None:
        with pytest.raises(ValueError, match="step_size"):
            LMS(step_size=step_size)  # type: ignore[arg-type]

    def test_zero_step_size_remains_a_supported_frozen_weight_control(self) -> None:
        optimizer = LMS(step_size=0.0)
        assert optimizer.to_config()["step_size"] == 0.0
        assert optimizer.init(1).step_size == 0.0

    @pytest.mark.parametrize("step_size", [1e-50, 2**-150])
    def test_positive_step_size_must_survive_float32_narrowing(
        self, step_size: float
    ) -> None:
        with pytest.raises(ValueError, match="remain nonzero"):
            LMS(step_size=step_size)

    def test_smallest_subnormal_step_size_remains_legal(self) -> None:
        smallest = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
        assert float(LMS(step_size=smallest).init(1).step_size) == smallest


class TestAGCBoundingNarrowing:
    """Positive AGC scalars must not silently execute as float32 zero."""

    @pytest.mark.parametrize("field", ["clip_factor", "eps"])
    @pytest.mark.parametrize("value", [1e-50, 2**-150])
    def test_positive_scalar_must_survive_float32_narrowing(
        self, field: str, value: float
    ) -> None:
        with pytest.raises(ValueError, match="remain nonzero"):
            AGCBounding(**{field: value})  # type: ignore[arg-type]

    def test_exact_zero_and_smallest_subnormal_remain_legal(self) -> None:
        smallest = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
        assert AGCBounding(clip_factor=0.0, eps=0.0).to_config() == {
            "type": "AGCBounding",
            "clip_factor": 0.0,
            "eps": 0.0,
        }
        config = AGCBounding(clip_factor=smallest, eps=smallest).to_config()
        assert config["clip_factor"] == smallest
        assert config["eps"] == smallest


class TestIDBD:
    """Tests for the IDBD optimizer."""

    def test_init_creates_correct_state(self):
        """IDBD init should create per-weight step-sizes and traces."""
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.001)
        state = optimizer.init(feature_dim=10)

        chex.assert_shape(state.log_step_sizes, (10,))
        chex.assert_shape(state.traces, (10,))
        chex.assert_trees_all_close(jnp.exp(state.log_step_sizes), jnp.full(10, 0.01))
        chex.assert_trees_all_close(state.traces, jnp.zeros(10))
        assert state.meta_step_size == pytest.approx(0.001)

    @pytest.mark.parametrize("initial_step_size", [float("nan"), float("inf"), 0.0, -0.1, True])
    def test_rejects_illegal_initial_step_size(self, initial_step_size: object) -> None:
        with pytest.raises(ValueError, match="initial_step_size"):
            IDBD(initial_step_size=initial_step_size)  # type: ignore[arg-type]

    @pytest.mark.parametrize("meta_step_size", [float("nan"), float("inf"), -0.1, True])
    def test_rejects_illegal_meta_step_size(self, meta_step_size: object) -> None:
        with pytest.raises(ValueError, match="meta_step_size"):
            IDBD(meta_step_size=meta_step_size)  # type: ignore[arg-type]

    def test_zero_meta_step_size_remains_legal(self) -> None:
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.0)
        state = optimizer.init(feature_dim=2)
        assert float(state.meta_step_size) == 0.0
        assert bool(jnp.all(jnp.isfinite(state.log_step_sizes)))

    def test_positive_meta_step_size_must_survive_float32_narrowing(self) -> None:
        with pytest.raises(ValueError, match="remain nonzero"):
            IDBD(meta_step_size=1e-100)

        smallest_subnormal = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
        state = IDBD(meta_step_size=smallest_subnormal).init(feature_dim=2)
        assert float(state.meta_step_size) == smallest_subnormal

    @pytest.mark.parametrize("initial_step_size", [1e-38, 1e-40])
    def test_subnormal_initial_step_size_keeps_finite_logs_and_can_update(
        self, initial_step_size: float
    ) -> None:
        narrowed = np.float32(initial_step_size)
        assert np.float32(0.0) < narrowed < np.finfo(np.float32).tiny
        expected_log = np.float32(math.log(float(narrowed)))

        optimizer = IDBD(initial_step_size=initial_step_size, meta_step_size=0.0)
        vector_state = optimizer.init(feature_dim=2)
        parameter_state = optimizer.init_for_shape((2, 2))

        np.testing.assert_array_equal(
            np.asarray(vector_state.log_step_sizes), np.full(2, expected_log)
        )
        np.testing.assert_array_equal(
            np.asarray(parameter_state.log_step_sizes), np.full((2, 2), expected_log)
        )

        vector_update = optimizer.update(
            vector_state,
            jnp.array(1.0, dtype=jnp.float32),
            jnp.ones(2, dtype=jnp.float32),
        )
        parameter_update = optimizer.update_from_gradient_checked(
            parameter_state, jnp.ones((2, 2), dtype=jnp.float32)
        )
        assert bool(vector_update.update_applied)
        assert bool(parameter_update.update_applied)

    @pytest.mark.parametrize("initial_step_size", [0.001, 0.01, 0.1, 1.0])
    def test_initial_log_stays_bit_identical_for_normal_step_sizes(
        self, initial_step_size: float
    ) -> None:
        direct = np.asarray(jnp.log(jnp.asarray(initial_step_size, dtype=jnp.float32)))
        optimizer = IDBD(initial_step_size=initial_step_size)
        np.testing.assert_array_equal(
            np.asarray(optimizer.init(3).log_step_sizes), np.full(3, direct)
        )
        np.testing.assert_array_equal(
            np.asarray(optimizer.init_for_shape((2, 3)).log_step_sizes), np.full((2, 3), direct)
        )

    def test_update_returns_correct_shapes(self, sample_observation):
        """IDBD update should return correctly shaped deltas."""
        optimizer = IDBD()
        state = optimizer.init(feature_dim=len(sample_observation))

        error = jnp.array(1.0)
        result = optimizer.update(state, error, sample_observation)

        chex.assert_shape(result.weight_delta, sample_observation.shape)
        chex.assert_shape(result.new_state.log_step_sizes, sample_observation.shape)
        chex.assert_shape(result.new_state.traces, sample_observation.shape)

    def test_step_sizes_adapt_with_consistent_gradients(self):
        """Step-sizes should increase when gradients consistently agree."""
        optimizer = IDBD(initial_step_size=0.1, meta_step_size=0.1)
        feature_dim = 5
        state = optimizer.init(feature_dim=feature_dim)

        # Consistent positive error and positive observation
        observation = jnp.ones(feature_dim)
        error = jnp.array(1.0)

        initial_step_sizes = jnp.exp(state.log_step_sizes)

        # Run multiple updates with consistent gradients
        for _ in range(10):
            result = optimizer.update(state, error, observation)
            state = result.new_state

        final_step_sizes = jnp.exp(state.log_step_sizes)

        # Step-sizes should have increased due to consistent gradient direction
        # (traces build up positive correlation)
        assert jnp.mean(final_step_sizes) >= jnp.mean(initial_step_sizes)

    def test_metrics_contain_step_size_info(self, sample_observation):
        """IDBD update should return step-size statistics in metrics."""
        optimizer = IDBD()
        state = optimizer.init(feature_dim=len(sample_observation))

        error = jnp.array(1.0)
        result = optimizer.update(state, error, sample_observation)

        assert "mean_step_size" in result.metrics
        assert "min_step_size" in result.metrics
        assert "max_step_size" in result.metrics

    def test_infinite_error_does_not_poison_step_sizes(self):
        """An inf error against fresh zero traces must skip adaptation.

        h=0 means "no gradient correlation yet": inf * 0 = NaN used to flow
        through the clip (clip(NaN) is NaN), leaving log step-sizes, the bias
        step-size, and every later finite update permanently NaN.
        """
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init(feature_dim=2)
        observation = jnp.ones(2, dtype=jnp.float32)

        poisoned = optimizer.update(state, jnp.array(jnp.inf, dtype=jnp.float32), observation)
        assert bool(jnp.all(jnp.isfinite(poisoned.new_state.log_step_sizes)))
        assert bool(jnp.isfinite(poisoned.new_state.bias_step_size))
        # Skipped adaptation keeps the previous (clipped) log step-sizes.
        chex.assert_trees_all_close(poisoned.new_state.log_step_sizes, state.log_step_sizes)

        recovered = optimizer.update(
            poisoned.new_state, jnp.array(1.0, dtype=jnp.float32), observation
        )
        assert bool(jnp.all(jnp.isfinite(recovered.new_state.log_step_sizes)))

    def test_collapsed_h_decay_does_not_multiply_inf_traces(self) -> None:
        """When 1 - alpha x^2 collapses to 0, leftover inf h-traces are 0*inf."""
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.0)
        state = optimizer.init(feature_dim=2)
        observation = jnp.array([10.0, 10.0], dtype=jnp.float32)
        state = state.replace(traces=jnp.full(2, jnp.inf, dtype=jnp.float32))
        raw = jnp.asarray(0.0, dtype=jnp.float32) * jnp.asarray(jnp.inf, dtype=jnp.float32)
        assert not bool(jnp.isfinite(raw))

        result = optimizer.update(state, jnp.array(1.0, dtype=jnp.float32), observation)
        assert bool(result.update_applied)
        chex.assert_tree_all_finite(result.new_state.traces)
        expected = jnp.exp(state.log_step_sizes) * observation
        chex.assert_trees_all_close(result.new_state.traces, expected)

    def test_finite_overflow_product_keeps_meta_update_zero(self):
        """|error * x| overflowing float32 must not NaN a zero-trace channel.

        (error * x) * h evaluates inf * 0 = NaN when the finite product
        overflows; the non-finite guard skips adaptation for that channel
        (previous log step-size kept), which equals the zero meta-update the
        h=0 contract demands.
        """
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init(feature_dim=2)
        observation = jnp.array([1e20, 1.0], dtype=jnp.float32)

        result = optimizer.update(state, jnp.array(1e20, dtype=jnp.float32), observation)
        assert bool(jnp.all(jnp.isfinite(result.new_state.log_step_sizes)))
        chex.assert_trees_all_close(result.new_state.log_step_sizes, state.log_step_sizes)

    def test_finite_gradients_still_adapt_after_guard(self):
        """The non-finite guard must not change ordinary adaptation."""
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.05)
        state = optimizer.init(feature_dim=2)
        observation = jnp.ones(2, dtype=jnp.float32)

        first = optimizer.update(state, jnp.array(1.0), observation)
        second = optimizer.update(first.new_state, jnp.array(1.0), observation)
        # Correlated errors on the same feature raise the log step-sizes.
        assert bool(jnp.all(second.new_state.log_step_sizes > state.log_step_sizes))


class TestAutostep:
    """Tests for the Autostep optimizer."""

    def test_init_creates_correct_state(self):
        """Autostep init should create per-weight step-sizes, traces, and normalizers."""
        optimizer = Autostep(initial_step_size=0.01, meta_step_size=0.001)
        state = optimizer.init(feature_dim=10)

        chex.assert_shape(state.step_sizes, (10,))
        chex.assert_shape(state.traces, (10,))
        chex.assert_shape(state.normalizers, (10,))
        chex.assert_trees_all_close(state.step_sizes, jnp.full(10, 0.01))
        chex.assert_trees_all_close(state.traces, jnp.zeros(10))
        # Normalizers init to 0 per Mahmood et al. 2012
        chex.assert_trees_all_close(state.normalizers, jnp.zeros(10))
        assert state.meta_step_size == pytest.approx(0.001)
        assert state.tau == pytest.approx(10000.0)

    @pytest.mark.parametrize(
        "initial_step_size", [float("nan"), float("inf"), 0.0, -0.1, True, False]
    )
    def test_rejects_illegal_initial_step_size(self, initial_step_size: object) -> None:
        with pytest.raises(ValueError, match="initial_step_size"):
            Autostep(initial_step_size=initial_step_size)  # type: ignore[arg-type]

    @pytest.mark.parametrize("meta_step_size", [float("nan"), float("inf"), -0.1, True])
    def test_rejects_illegal_meta_step_size(self, meta_step_size: object) -> None:
        with pytest.raises(ValueError, match="meta_step_size"):
            Autostep(meta_step_size=meta_step_size)  # type: ignore[arg-type]

    @pytest.mark.parametrize("meta_step_size", [1e-50, 2**-150])
    def test_positive_meta_step_size_must_survive_float32_narrowing(
        self, meta_step_size: float
    ) -> None:
        with pytest.raises(ValueError, match="remain nonzero"):
            Autostep(meta_step_size=meta_step_size)

    def test_zero_and_smallest_subnormal_meta_step_size_remain_legal(self) -> None:
        smallest = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
        assert float(Autostep(meta_step_size=0.0).init(1).meta_step_size) == 0.0
        assert float(Autostep(meta_step_size=smallest).init(1).meta_step_size) == smallest

    @pytest.mark.parametrize("tau", [float("nan"), float("inf"), 0.0, -0.1, True, False])
    def test_rejects_illegal_tau(self, tau: object) -> None:
        with pytest.raises(ValueError, match="tau"):
            Autostep(tau=tau)  # type: ignore[arg-type]

    def test_update_returns_correct_shapes(self, sample_observation):
        """Autostep update should return correctly shaped deltas."""
        optimizer = Autostep()
        state = optimizer.init(feature_dim=len(sample_observation))

        error = jnp.array(1.0)
        result = optimizer.update(state, error, sample_observation)

        chex.assert_shape(result.weight_delta, sample_observation.shape)
        chex.assert_shape(result.new_state.step_sizes, sample_observation.shape)
        chex.assert_shape(result.new_state.traces, sample_observation.shape)
        chex.assert_shape(result.new_state.normalizers, sample_observation.shape)

    def test_normalizers_adapt_to_meta_gradient_magnitude(self):
        """Normalizers should track |δ*x*h| — needs 2+ steps since h starts at 0."""
        optimizer = Autostep(initial_step_size=0.1, meta_step_size=0.1)
        feature_dim = 5
        state = optimizer.init(feature_dim=feature_dim)

        large_observation = jnp.ones(feature_dim) * 10.0
        error = jnp.array(1.0)

        # First step: h=0 so meta_gradient = δ*x*h = 0, v stays 0
        result1 = optimizer.update(state, error, large_observation)
        chex.assert_trees_all_close(result1.new_state.normalizers, jnp.zeros(feature_dim))

        # Second step: h is nonzero from first step, so meta_gradient > 0
        result2 = optimizer.update(result1.new_state, error, large_observation)

        # Normalizers should now be positive (tracking |δ*x*h|)
        chex.assert_trees_all_equal_comparator(
            lambda x, y: jnp.all(x > y),
            lambda x, y: f"Expected {x} > {y}",
            result2.new_state.normalizers,
            jnp.zeros(feature_dim),
        )

    def test_step_sizes_adapt_with_consistent_gradients(self):
        """Step-sizes should increase when gradients consistently agree."""
        optimizer = Autostep(initial_step_size=0.1, meta_step_size=0.1)
        feature_dim = 5
        state = optimizer.init(feature_dim=feature_dim)

        observation = jnp.ones(feature_dim)
        error = jnp.array(1.0)

        initial_step_sizes = state.step_sizes

        # Run multiple updates with consistent gradients
        for _ in range(10):
            result = optimizer.update(state, error, observation)
            state = result.new_state

        final_step_sizes = state.step_sizes

        # Step-sizes should have increased on average
        assert jnp.mean(final_step_sizes) >= jnp.mean(initial_step_sizes)

    def test_metrics_contain_normalizer_info(self, sample_observation):
        """Autostep update should return normalizer statistics in metrics."""
        optimizer = Autostep()
        state = optimizer.init(feature_dim=len(sample_observation))

        error = jnp.array(1.0)
        result = optimizer.update(state, error, sample_observation)

        assert "mean_step_size" in result.metrics
        assert "min_step_size" in result.metrics
        assert "max_step_size" in result.metrics
        assert "mean_normalizer" in result.metrics

    def test_overshoot_prevention_bounds_effective_step_size(self):
        """M normalization should prevent sum(alpha_i * x_i^2) from exceeding 1."""
        # Use large step-sizes and large observations to trigger M > 1
        optimizer = Autostep(initial_step_size=1.0, meta_step_size=0.1)
        feature_dim = 10
        state = optimizer.init(feature_dim=feature_dim)

        large_observation = jnp.ones(feature_dim) * 5.0
        error = jnp.array(1.0)

        result = optimizer.update(state, error, large_observation)

        # After M normalization: sum(alpha_i * x_i^2) + alpha_bias <= 1.0
        effective = (
            jnp.sum(result.new_state.step_sizes * large_observation**2)
            + result.new_state.bias_step_size
        )
        assert float(effective) <= 1.0 + 1e-6

    @pytest.mark.parametrize("magnitude", [3e3, 1e4, 1e5])
    def test_overshoot_bound_holds_at_large_feature_scale(self, magnitude: float):
        """The Algorithm 5 guarantee must survive the numerical-safety clip.

        Normalization is the last operation on alpha in Mahmood et al. 2012
        (Algorithm 5 lines 8-10), precisely so sum(alpha_i * x_i^2) <= 1 at
        update time; a floor applied afterwards can raise alpha back above
        the normalized value once sum(x_i^2) is large enough, turning the
        overshoot guard into an error amplifier.
        """
        optimizer = Autostep(initial_step_size=0.01, meta_step_size=0.01)
        feature_dim = 100
        state = optimizer.init(feature_dim=feature_dim)

        observation = jnp.ones(feature_dim) * magnitude
        error = jnp.array(1.0)
        result = optimizer.update(state, error, observation)

        effective = (
            jnp.sum(result.new_state.step_sizes * observation**2)
            + result.new_state.bias_step_size
        )
        assert float(effective) <= 1.0 + 1e-4

        prediction_change = float(
            jnp.dot(result.weight_delta, observation) + result.bias_delta
        )
        assert abs(1.0 - prediction_change) <= 1.0 + 1e-4

    def test_overshoot_bound_holds_on_gradient_path_at_large_scale(self):
        """The shape-generic path shares the Algorithm 5 guarantee."""
        optimizer = Autostep(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init_for_shape((100,))
        gradient = jnp.ones(100) * 1e4
        error = jnp.array(1.0)

        step, new_state = optimizer.update_from_gradient(state, gradient, error=error)

        effective = float(jnp.sum(new_state.step_sizes * gradient**2))
        assert effective <= 1.0 + 1e-4

    def test_normalizer_tracks_meta_gradient_not_primary(self):
        """v_i should track |δ*x*h| (meta-gradient), not |δ*x| (primary gradient)."""
        optimizer = Autostep(initial_step_size=0.1, meta_step_size=0.1)
        feature_dim = 3
        state = optimizer.init(feature_dim=feature_dim)

        observation = jnp.array([1.0, 2.0, 3.0])
        error = jnp.array(5.0)

        # Run 3 steps to build up traces
        for _ in range(3):
            result = optimizer.update(state, error, observation)
            state = result.new_state

        # v_i should be proportional to |δ*x_i*h_i|, not |δ*x_i|
        # With consistent gradients, h_i grows roughly like α_i*δ*x_i
        # so v_i ~ |δ*x_i * α_i*δ*x_i| = α_i*δ²*x_i²
        # Features with larger x should have disproportionately larger v
        # (v ~ x² rather than v ~ x if it were tracking primary gradient)
        v = state.normalizers
        # v[2]/v[0] should be closer to (3/1)^2 = 9 than to (3/1) = 3
        ratio = float(v[2]) / float(jnp.maximum(v[0], 1e-10))
        assert ratio > 4.0  # Well above linear (3), closer to quadratic (9)

    def test_nonfinite_meta_gradient_does_not_poison_adaptation_state(self):
        """A non-finite correlation must preserve the last finite meta-state."""
        optimizer = Autostep(initial_step_size=0.01, meta_step_size=0.01)
        observation = jnp.ones(2, dtype=jnp.float32)
        state = optimizer.init(feature_dim=2)

        fresh = optimizer.update(state, jnp.array(jnp.inf), observation).new_state
        chex.assert_trees_all_close(fresh.step_sizes, state.step_sizes)
        chex.assert_trees_all_close(fresh.normalizers, state.normalizers)
        chex.assert_trees_all_close(fresh.traces, state.traces)
        chex.assert_trees_all_close(fresh.bias_step_size, state.bias_step_size)
        chex.assert_trees_all_close(fresh.bias_normalizer, state.bias_normalizer)
        chex.assert_trees_all_close(fresh.bias_trace, state.bias_trace)

        warmed = state
        for _ in range(5):
            warmed = optimizer.update(warmed, jnp.array(1.0), observation).new_state
        finite_reference = optimizer.update(warmed, jnp.array(1.0), observation).new_state
        guarded = optimizer.update(warmed, jnp.array(jnp.inf), observation).new_state
        chex.assert_trees_all_close(guarded.step_sizes, warmed.step_sizes)
        chex.assert_trees_all_close(guarded.normalizers, warmed.normalizers)
        chex.assert_trees_all_close(guarded.traces, warmed.traces)
        chex.assert_trees_all_close(guarded.bias_step_size, warmed.bias_step_size)
        chex.assert_trees_all_close(guarded.bias_normalizer, warmed.bias_normalizer)
        chex.assert_trees_all_close(guarded.bias_trace, warmed.bias_trace)

        recovered = optimizer.update(guarded, jnp.array(1.0), observation).new_state
        chex.assert_trees_all_close(recovered, finite_reference)

    def test_gradient_path_nonfinite_correlation_keeps_meta_state_finite(self):
        """The arbitrary-shape Autostep path has the same guarded meta-update."""
        optimizer = Autostep(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init_for_shape((4, 3))

        _, guarded = optimizer.update_from_gradient(
            state,
            jnp.full((4, 3), jnp.inf, dtype=jnp.float32),
            error=jnp.array(1.0),
        )

        chex.assert_trees_all_close(guarded.step_sizes, state.step_sizes)
        chex.assert_trees_all_close(guarded.normalizers, state.normalizers)
        chex.assert_trees_all_close(guarded.traces, state.traces)

        finite_gradient = jnp.full((4, 3), 0.1, dtype=jnp.float32)
        finite_step, recovered = optimizer.update_from_gradient(
            guarded, finite_gradient, error=jnp.array(1.0)
        )
        reference_step, reference = optimizer.update_from_gradient(
            state, finite_gradient, error=jnp.array(1.0)
        )
        chex.assert_trees_all_close(finite_step, reference_step)
        chex.assert_trees_all_close(recovered, reference)

    def test_finite_square_overflow_does_not_poison_autostep_state(self):
        """Finite inputs whose squared feature overflows must fail closed."""
        optimizer = Autostep(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init(feature_dim=2)

        result = optimizer.update(
            state,
            jnp.array(0.0, dtype=jnp.float32),
            jnp.array([1e20, 1.0], dtype=jnp.float32),
        )

        assert not bool(result.update_applied)
        chex.assert_tree_all_finite(result.new_state)
        chex.assert_trees_all_equal(result.new_state, state)
        chex.assert_trees_all_equal(result.weight_delta, jnp.zeros(2))
        chex.assert_trees_all_equal(result.bias_delta, jnp.array(0.0))
        chex.assert_tree_all_finite(result.weight_delta)

    def test_infinite_error_on_silent_feature_has_zero_channel_update(self):
        """A non-finite public error rejects the complete optimizer update."""
        optimizer = Autostep(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init(feature_dim=2)

        result = optimizer.update(
            state,
            jnp.array(jnp.inf, dtype=jnp.float32),
            jnp.array([0.0, 1.0], dtype=jnp.float32),
        )

        assert not bool(result.update_applied)
        chex.assert_trees_all_equal(result.weight_delta, jnp.zeros(2))
        chex.assert_trees_all_equal(result.bias_delta, jnp.array(0.0))
        chex.assert_trees_all_equal(result.new_state, state)

    def test_collapsed_h_decay_does_not_multiply_inf_traces(self) -> None:
        """When 1 - alpha z^2 collapses to 0, leftover inf h-traces are 0*inf.

        The linear Autostep path jointly normalizes bias into M, so the
        collapse is exact on the bias-free parameter path.
        """
        optimizer = Autostep(initial_step_size=0.01, meta_step_size=0.0)
        state = optimizer.init_for_shape((1,))
        state = state.replace(traces=jnp.full(1, jnp.inf, dtype=jnp.float32))
        raw = jnp.asarray(0.0, dtype=jnp.float32) * jnp.asarray(jnp.inf, dtype=jnp.float32)
        assert not bool(jnp.isfinite(raw))

        result = optimizer.update_from_gradient_checked(
            state,
            jnp.array([10.0], dtype=jnp.float32),
            error=jnp.array(1.0, dtype=jnp.float32),
        )
        assert bool(result.update_applied)
        chex.assert_tree_all_finite(result.new_state.traces)

    def test_nonfinite_guards_compile_under_jit(self):
        import jax

        optimizer = Autostep(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init(feature_dim=2)
        result = jax.jit(optimizer.update)(
            state,
            jnp.array(jnp.inf, dtype=jnp.float32),
            jnp.array([0.0, 1.0], dtype=jnp.float32),
        )
        assert not bool(result.update_applied)
        chex.assert_trees_all_equal(result.weight_delta, jnp.zeros(2))
        chex.assert_tree_all_finite(result.new_state)

        param_state = optimizer.init_for_shape((2,))
        _, guarded = jax.jit(
            lambda current, gradient: optimizer.update_from_gradient(
                current, gradient, error=jnp.array(1.0)
            )
        )(param_state, jnp.full((2,), jnp.inf, dtype=jnp.float32))
        chex.assert_tree_all_finite(guarded)


class TestAutostepGTDLambda:
    """Tests for the Autostep-for-GTD(lambda) optimizer.

    Reference: Kearney, Veeriah, Travnik, Pilarski, Sutton 2019,
    "Learning Feature Relevance Through Step Size Adaptation in
    Temporal-Difference Learning". The Step 1 supervised limit (gamma=0,
    lamda=0, rho=1) reduces to standard Autostep, so this class
    primarily pins shape/finite/JIT/config behaviour and the supervised
    numerical-equivalence guarantee.
    """

    def test_init_creates_correct_state(self):
        """init should produce per-weight step-sizes, traces, normalizers, and z."""
        optimizer = AutostepGTDLambda(initial_step_size=0.02, meta_step_size=0.005)
        state = optimizer.init(feature_dim=7)

        chex.assert_shape(state.step_sizes, (7,))
        chex.assert_shape(state.traces, (7,))
        chex.assert_shape(state.normalizers, (7,))
        chex.assert_shape(state.eligibility_traces, (7,))
        chex.assert_trees_all_close(state.step_sizes, jnp.full(7, 0.02))
        chex.assert_trees_all_close(state.traces, jnp.zeros(7))
        chex.assert_trees_all_close(state.normalizers, jnp.zeros(7))
        chex.assert_trees_all_close(state.eligibility_traces, jnp.zeros(7))
        assert state.meta_step_size == pytest.approx(0.005)
        assert state.tau == pytest.approx(10000.0)
        assert state.trace_decay == pytest.approx(0.0)

    def test_update_returns_correct_shapes_and_finite(self, sample_observation):
        """update should return correctly shaped, finite deltas across multiple steps."""
        optimizer = AutostepGTDLambda()
        state = optimizer.init(feature_dim=len(sample_observation))

        for _ in range(5):
            result = optimizer.update(state, jnp.array(1.0), sample_observation)
            chex.assert_shape(result.weight_delta, sample_observation.shape)
            chex.assert_shape(result.new_state.step_sizes, sample_observation.shape)
            chex.assert_shape(result.new_state.eligibility_traces, sample_observation.shape)
            chex.assert_tree_all_finite(result.weight_delta)
            chex.assert_tree_all_finite(result.bias_delta)
            chex.assert_tree_all_finite(result.new_state)
            state = result.new_state

    def test_zero_trace_decay_does_not_multiply_inf_eligibility(self) -> None:
        """Default trace_decay is 0; 0 * inf eligibility is NaN and would freeze."""
        optimizer = AutostepGTDLambda()
        state = optimizer.init(feature_dim=2)
        state = state.replace(
            eligibility_traces=jnp.full(2, jnp.inf, dtype=jnp.float32),
            bias_eligibility_trace=jnp.asarray(jnp.inf, dtype=jnp.float32),
        )
        observation = jnp.asarray([0.5, -0.25], dtype=jnp.float32)
        result = optimizer.update(state, jnp.asarray(1.0, dtype=jnp.float32), observation)
        assert bool(result.update_applied)
        chex.assert_trees_all_close(result.new_state.eligibility_traces, observation)

    def test_jit_compiles(self):
        """update should compile under jax.jit."""
        import jax

        optimizer = AutostepGTDLambda(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init(feature_dim=4)
        update_jit = jax.jit(optimizer.update)
        observation = jnp.array([0.1, -0.5, 1.0, 2.0], dtype=jnp.float32)

        result = update_jit(state, jnp.array(1.0, dtype=jnp.float32), observation)

        chex.assert_tree_all_finite(result.weight_delta)
        chex.assert_tree_all_finite(result.new_state)

    def test_supervised_matches_autostep_numerically(self):
        """gamma=lambda=0 supervised case matches Autostep within 1e-5 over 10 steps.

        Pins the Step 1 footnote-11 closure: Autostep-for-GTD(lambda) in the
        supervised limit (the Step 1 baseline) is the same algorithm as
        Autostep on the weight, bias, trace, normalizer, and step-size paths.
        """
        autostep = Autostep(initial_step_size=0.03, meta_step_size=0.02, tau=2000.0)
        gtd = AutostepGTDLambda(
            initial_step_size=0.03, meta_step_size=0.02, tau=2000.0, trace_decay=0.0
        )

        feature_dim = 6
        state_a = autostep.init(feature_dim=feature_dim)
        state_g = gtd.init(feature_dim=feature_dim)

        observations = jnp.array(
            [
                [1.0, 0.5, -0.25, 0.75, -1.0, 0.0],
                [0.2, -0.4, 0.6, -0.8, 1.2, -0.3],
                [-1.5, 0.9, 0.1, -0.7, 0.4, 1.1],
                [0.6, 1.3, -0.5, 0.0, 0.2, -0.9],
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                [-0.3, 0.7, 1.4, -1.1, 0.05, 0.8],
                [0.45, -0.55, 0.65, -0.75, 0.85, -0.95],
                [1.1, -0.4, 0.3, 0.6, -0.2, 0.5],
                [0.0, 0.5, -0.5, 1.0, -1.0, 0.25],
                [0.8, -0.6, 0.4, -0.2, 0.1, -0.9],
            ],
            dtype=jnp.float32,
        )
        errors = jnp.array(
            [1.5, -0.7, 0.4, 1.0, -1.2, 0.6, -0.3, 0.8, -0.5, 0.9],
            dtype=jnp.float32,
        )

        for x, e in zip(observations, errors, strict=True):
            res_a = autostep.update(state_a, e, x)
            res_g = gtd.update(state_g, e, x)
            chex.assert_trees_all_close(
                res_g.weight_delta, res_a.weight_delta, atol=1e-5, rtol=1e-5
            )
            chex.assert_trees_all_close(res_g.bias_delta, res_a.bias_delta, atol=1e-5)
            chex.assert_trees_all_close(
                res_g.new_state.step_sizes,
                res_a.new_state.step_sizes,
                atol=1e-5,
                rtol=1e-5,
            )
            chex.assert_trees_all_close(
                res_g.new_state.traces,
                res_a.new_state.traces,
                atol=1e-5,
                rtol=1e-5,
            )
            chex.assert_trees_all_close(
                res_g.new_state.normalizers,
                res_a.new_state.normalizers,
                atol=1e-5,
                rtol=1e-5,
            )
            state_a = res_a.new_state
            state_g = res_g.new_state

    def test_config_round_trip(self):
        """to_config / optimizer_from_config should roundtrip."""
        opt = AutostepGTDLambda(
            initial_step_size=0.02, meta_step_size=0.05, tau=4000.0, trace_decay=0.7
        )
        config = opt.to_config()
        assert config["type"] == "AutostepGTDLambda"
        restored = optimizer_from_config(config)
        assert isinstance(restored, AutostepGTDLambda)
        assert restored._initial_step_size == 0.02
        assert restored._meta_step_size == 0.05
        assert restored._tau == 4000.0
        assert restored._trace_decay == 0.7

    def test_eligibility_trace_accumulates_with_lambda(self):
        """With trace_decay > 0 the eligibility trace should accumulate."""
        optimizer = AutostepGTDLambda(initial_step_size=0.01, meta_step_size=0.01, trace_decay=0.5)
        state = optimizer.init(feature_dim=3)
        observation = jnp.array([1.0, 0.5, -0.25], dtype=jnp.float32)

        result1 = optimizer.update(state, jnp.array(1.0), observation)
        chex.assert_trees_all_close(result1.new_state.eligibility_traces, observation, atol=1e-6)

        result2 = optimizer.update(result1.new_state, jnp.array(1.0), observation)
        expected = 0.5 * observation + observation
        chex.assert_trees_all_close(result2.new_state.eligibility_traces, expected, atol=1e-6)


    def test_bias_update_uses_accumulated_bias_eligibility(self):
        """The bias is a weight on the constant feature, so it must use z_bias."""
        optimizer = AutostepGTDLambda(
            initial_step_size=0.01, meta_step_size=0.0, trace_decay=0.5
        )
        state = optimizer.init(feature_dim=1)
        observation = jnp.array([1.0], dtype=jnp.float32)
        error = jnp.array(1.0, dtype=jnp.float32)

        first = optimizer.update(state, error, observation)
        second = optimizer.update(first.new_state, error, observation)

        assert float(second.new_state.bias_eligibility_trace) == pytest.approx(1.5)
        assert float(second.bias_delta) == pytest.approx(0.015, rel=1e-6)
        chex.assert_trees_all_close(second.bias_delta, second.weight_delta[0], rtol=1e-6)

    def test_constant_feature_weight_and_bias_paths_stay_symmetric(self):
        """With a constant unit feature, z_weight == z_bias must force exact
        weight/bias symmetry through meta-gradient, normalizer, effective-step
        normalization, and delta (review finding on 27e35f6f: with the bias
        eligibility only post-multiplied onto the delta, nonzero meta
        adaptation diverged the two step sizes).

        A nonzero meta step size and a nontrivial error sequence are required
        to exercise the meta paths; ``meta_step_size=0`` hides the mismatch.
        """
        optimizer = AutostepGTDLambda(
            initial_step_size=0.2, meta_step_size=0.1, tau=100.0, trace_decay=0.8
        )
        state = optimizer.init(feature_dim=1)
        observation = jnp.array([1.0], dtype=jnp.float32)

        result = None
        for error_value in (1.0, -0.2, 0.7):
            result = optimizer.update(
                state, jnp.asarray(error_value, dtype=jnp.float32), observation
            )
            state = result.new_state

        assert result is not None
        # The accumulated traces coincide on the constant feature...
        assert float(state.eligibility_traces[0]) == pytest.approx(2.44, abs=1e-6)
        assert float(state.bias_eligibility_trace) == pytest.approx(2.44, abs=1e-6)
        # ...so every adapted quantity must coincide exactly.
        assert float(state.step_sizes[0]) == float(state.bias_step_size)
        chex.assert_trees_all_close(
            result.bias_delta, result.weight_delta[0], rtol=0.0, atol=0.0
        )

    def test_bias_eligibility_enters_effective_step_normalization(self):
        """z_bias must sit inside the joint overshoot normalization, not only
        scale the final delta. With ``meta_step_size=0`` the deltas have a
        closed form: after two steps with ``trace_decay=0.5`` and observation
        2, ``z_weight = 3`` and ``z_bias = 1.5``, so
        ``M = max(0.2*9 + 0.2*2.25, 1) = 2.25`` and the deltas are
        ``alpha/M * delta * z``. The post-scale variant normalizes the bias
        with the stale implicit feature 1 instead (M = 2.0) and cannot match.
        """
        optimizer = AutostepGTDLambda(
            initial_step_size=0.2, meta_step_size=0.0, tau=100.0, trace_decay=0.5
        )
        state = optimizer.init(feature_dim=1)
        observation = jnp.array([2.0], dtype=jnp.float32)

        first = optimizer.update(state, jnp.asarray(1.0, dtype=jnp.float32), observation)
        second = optimizer.update(
            first.new_state, jnp.asarray(-0.2, dtype=jnp.float32), observation
        )

        assert float(second.new_state.eligibility_traces[0]) == pytest.approx(3.0)
        assert float(second.new_state.bias_eligibility_trace) == pytest.approx(1.5)
        assert float(second.weight_delta[0]) == pytest.approx(0.2 / 2.25 * -0.2 * 3.0, rel=1e-5)
        assert float(second.bias_delta) == pytest.approx(0.2 / 2.25 * -0.2 * 1.5, rel=1e-5)

class TestObGD:
    """Tests for the ObGD optimizer."""

    def test_init_creates_correct_state(self):
        """ObGD init should create state with traces and parameters."""
        optimizer = ObGD(step_size=1.0, kappa=2.0)
        state = optimizer.init(feature_dim=10)

        chex.assert_shape(state.traces, (10,))
        chex.assert_trees_all_close(state.traces, jnp.zeros(10))
        assert state.step_size == pytest.approx(1.0)
        assert state.kappa == pytest.approx(2.0)
        assert state.gamma == pytest.approx(0.0)
        assert state.lamda == pytest.approx(0.0)

    @pytest.mark.parametrize("step_size", [float("nan"), float("inf"), 0.0, -0.1, True, False])
    def test_rejects_illegal_step_size(self, step_size: object) -> None:
        with pytest.raises(ValueError, match="step_size"):
            ObGD(step_size=step_size)  # type: ignore[arg-type]

    @pytest.mark.parametrize("kappa", [float("nan"), float("inf"), -0.1, True])
    def test_rejects_illegal_kappa(self, kappa: object) -> None:
        with pytest.raises(ValueError, match="kappa"):
            ObGD(kappa=kappa)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "field,value",
        [
            ("gamma", float("nan")),
            ("gamma", float("inf")),
            ("gamma", -0.1),
            ("gamma", 1.1),
            ("gamma", True),
            ("lamda", float("nan")),
            ("lamda", float("inf")),
            ("lamda", -0.1),
            ("lamda", 1.1),
            ("lamda", True),
        ],
    )
    def test_rejects_illegal_gamma_lamda(self, field: str, value: object) -> None:
        with pytest.raises(ValueError, match=field):
            ObGD(**{field: value})  # type: ignore[arg-type]

    def test_update_returns_correct_shapes(self, sample_observation):
        """ObGD update should return correctly shaped deltas."""
        optimizer = ObGD()
        state = optimizer.init(feature_dim=len(sample_observation))

        error = jnp.array(1.0)
        result = optimizer.update(state, error, sample_observation)

        chex.assert_shape(result.weight_delta, sample_observation.shape)
        chex.assert_shape(result.new_state.traces, sample_observation.shape)

    def test_no_trace_mode_matches_lms_when_unbounded(self):
        """With gamma=0, small error, and kappa=0, ObGD should match LMS."""
        feature_dim = 5
        step_size = 0.1
        # kappa=0 means bounding never activates (dot_product = 0 < 1)
        obgd = ObGD(step_size=step_size, kappa=0.0)
        lms = LMS(step_size=step_size)

        obgd_state = obgd.init(feature_dim)
        lms_state = lms.init(feature_dim)

        observation = jnp.ones(feature_dim) * 0.5
        error = jnp.array(0.5)

        obgd_result = obgd.update(obgd_state, error, observation)
        lms_result = lms.update(lms_state, error, observation)

        chex.assert_trees_all_close(obgd_result.weight_delta, lms_result.weight_delta, atol=1e-6)

    def test_bounding_activates_with_large_errors(self):
        """Bounding should reduce effective step-size with large errors."""
        optimizer = ObGD(step_size=1.0, kappa=2.0)
        feature_dim = 5
        state = optimizer.init(feature_dim)

        observation = jnp.ones(feature_dim)

        # Small error - may not trigger bounding
        small_error = jnp.array(0.01)
        small_result = optimizer.update(state, small_error, observation)
        small_eff = small_result.metrics["effective_step_size"]

        # Large error - should trigger bounding
        large_error = jnp.array(100.0)
        large_result = optimizer.update(state, large_error, observation)
        large_eff = large_result.metrics["effective_step_size"]

        # Effective step-size should be smaller for large errors
        assert float(large_eff) < float(small_eff)

    def test_traces_accumulate_with_nonzero_gamma_lamda(self):
        """Traces should accumulate over steps with nonzero gamma and lamda."""
        optimizer = ObGD(step_size=1.0, kappa=2.0, gamma=0.9, lamda=0.8)
        feature_dim = 3
        state = optimizer.init(feature_dim)

        observation = jnp.array([1.0, 2.0, 3.0])
        error = jnp.array(1.0)

        # First update: traces = 0*0.72 + obs = obs
        result1 = optimizer.update(state, error, observation)
        chex.assert_trees_all_close(result1.new_state.traces, observation)

        # Second update: traces = 0.72*obs + obs = 1.72*obs
        result2 = optimizer.update(result1.new_state, error, observation)
        expected = 0.9 * 0.8 * observation + observation
        chex.assert_trees_all_close(result2.new_state.traces, expected, atol=1e-6)

    def test_effective_step_size_never_exceeds_base(self):
        """Effective step-size should never exceed the base step-size."""
        optimizer = ObGD(step_size=0.5, kappa=2.0)
        feature_dim = 10
        state = optimizer.init(feature_dim)

        observation = jnp.ones(feature_dim) * 0.1
        error = jnp.array(5.0)

        result = optimizer.update(state, error, observation)
        eff = result.metrics["effective_step_size"]
        assert float(eff) <= 0.5 + 1e-7

    def test_produces_finite_updates(self, sample_observation):
        """ObGD should produce finite updates."""
        optimizer = ObGD()
        state = optimizer.init(feature_dim=len(sample_observation))

        error = jnp.array(1.0)
        result = optimizer.update(state, error, sample_observation)

        chex.assert_tree_all_finite(result.weight_delta)
        chex.assert_tree_all_finite(result.bias_delta)

    def test_zero_trace_decay_does_not_multiply_inf_traces(self) -> None:
        """Default gamma*lamda is 0; 0 * inf traces is NaN and would freeze."""
        optimizer = ObGD(step_size=0.1, kappa=2.0)
        state = optimizer.init(2)
        state = state.replace(
            traces=jnp.full(2, jnp.inf, dtype=jnp.float32),
            bias_trace=jnp.asarray(jnp.inf, dtype=jnp.float32),
        )
        raw = jnp.asarray(0.0, dtype=jnp.float32) * jnp.asarray(jnp.inf, dtype=jnp.float32)
        assert not bool(jnp.isfinite(raw))

        observation = jnp.asarray([0.5, -0.25], dtype=jnp.float32)
        result = optimizer.update(state, jnp.asarray(1.0, dtype=jnp.float32), observation)
        assert bool(result.update_applied)
        chex.assert_trees_all_close(result.new_state.traces, observation)
        assert bool(jnp.isfinite(result.new_state.bias_trace))

    def test_huge_traces_keep_finite_bounded_step(self) -> None:
        """A bound that overflows float32 must rescale, not drop the update.

        With traces of 1e30 and step_size 1e30 the true bound is 6e60, so
        the direct product overflows float32. The factored bound keeps
        the finite 1/6 weight step and the 1.67e-31 bias step and
        effective step size.
        """
        optimizer = ObGD(step_size=1e30, kappa=2.0, gamma=0.0, lamda=0.0)
        state = optimizer.init(3)
        result = optimizer.update(
            state,
            jnp.array(1.0, dtype=jnp.float32),
            jnp.array([1e30, 1e30, 1e30], dtype=jnp.float32),
        )
        assert bool(result.update_applied)
        chex.assert_trees_all_close(
            result.weight_delta,
            jnp.full(3, 1.0 / 6.0, dtype=jnp.float32),
            rtol=1e-5,
            atol=1e-7,
        )
        assert float(result.bias_delta) == pytest.approx(1.0 / 6e30, rel=1e-5, abs=0.0)
        assert float(result.metrics["effective_step_size"]) == pytest.approx(
            1.0 / 6e30, rel=1e-5, abs=0.0
        )
        chex.assert_trees_all_close(result.new_state.traces, jnp.full(3, 1e30))

    def test_huge_trace_sum_keeps_finite_bounded_step(self) -> None:
        """An overflowing L1 trace sum must rescale, not drop the update.

        Ten traces of 1e38 sum to 1e39, past float32 max, so the true
        weight steps are 1e38 / (2 * 1e39) = 0.05 each. The bias step's
        true value is subnormal and flushes to zero under FTZ, so only its
        magnitude is asserted.
        """
        optimizer = ObGD(step_size=1e30, kappa=2.0, gamma=0.0, lamda=0.0)
        state = optimizer.init(10)
        result = optimizer.update(
            state,
            jnp.array(1.0, dtype=jnp.float32),
            jnp.full((10,), 1e38, dtype=jnp.float32),
        )
        assert bool(result.update_applied)
        chex.assert_trees_all_close(
            result.weight_delta,
            jnp.full((10,), 0.05, dtype=jnp.float32),
            rtol=1e-5,
            atol=1e-7,
        )
        assert abs(float(result.bias_delta)) <= 1e-38

    def test_huge_trace_sum_respects_original_step_size(self) -> None:
        """An overflowing norm can still leave the true bound below one."""
        optimizer = ObGD(step_size=1e-30, kappa=1e-30)
        result = optimizer.update(
            optimizer.init(2),
            jnp.array(1.0, dtype=jnp.float32),
            jnp.array([2e38, -2e38], dtype=jnp.float32),
        )
        assert bool(result.update_applied)
        np.testing.assert_allclose(result.weight_delta, [2e8, -2e8], rtol=1e-5)
        assert float(result.metrics["effective_step_size"]) == pytest.approx(
            1e-30, rel=1e-5, abs=0.0
        )
        assert float(result.metrics["bounding_factor"]) == pytest.approx(
            4e-22, rel=1e-5, abs=0.0
        )

    @pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
    @pytest.mark.parametrize(
        ("step_size", "kappa"),
        [(1e-30, 1e-30), (1e-38, 1e-38), (1.0, 1e-38), (1e-38, 1.0), (1e-38, 0.0)],
    )
    def test_overflowing_trace_sum_respects_small_parameters(
        self, step_size: float, kappa: float, jit: bool
    ) -> None:
        optimizer = ObGD(step_size=step_size, kappa=kappa)
        observation = jnp.asarray([2e38, 2e38], dtype=jnp.float32)
        update = jax.jit(optimizer.update) if jit else optimizer.update
        result = update(optimizer.init(2), jnp.float32(1.0), observation)

        # Compute the reference from the stored float32 inputs without overflowing the sum.
        traces = np.asarray(observation, dtype=np.float64)
        alpha = float(np.float32(step_size))
        bound = alpha * float(np.float32(kappa)) * (np.abs(traces).sum() + 1.0)
        effective = alpha / max(bound, 1.0)
        assert bool(result.update_applied)
        np.testing.assert_allclose(result.weight_delta, effective * traces, rtol=1e-5)
        assert float(result.metrics["bounding_factor"]) == pytest.approx(bound, rel=1e-5, abs=0)
        if bound <= 1.0:
            assert float(result.metrics["effective_step_size"]) == alpha

    def test_collapsed_infinite_bound_from_finite_inputs_commits_noop_step(self) -> None:
        """When M overflows to +inf from finite inputs, alpha_eff collapses to 0 and commits."""
        optimizer = ObGD(step_size=1.0, kappa=2.0)
        state = optimizer.init(2)
        observation = jnp.asarray([1e20, 1.0], dtype=jnp.float32)
        result = optimizer.update(state, jnp.asarray(1e25, dtype=jnp.float32), observation)
        assert bool(result.update_applied)
        chex.assert_trees_all_close(result.weight_delta, jnp.zeros(2, dtype=jnp.float32))
        assert float(result.bias_delta) == 0.0
        assert float(result.metrics["effective_step_size"]) == 0.0
        assert bool(jnp.isfinite(result.metrics["bounding_factor"]))
        chex.assert_trees_all_close(result.new_state.traces, observation)

    def test_zero_kappa_with_large_finite_error_and_traces_avoids_nan_and_overflow(
        self,
    ) -> None:
        """kappa=0 must skip 0 * inf in M and reassociate alpha * error * z."""
        optimizer = ObGD(step_size=1e-30, kappa=0.0)
        state = optimizer.init(2)
        observation = jnp.asarray([1e20, 1.0], dtype=jnp.float32)
        result = optimizer.update(state, jnp.asarray(1e25, dtype=jnp.float32), observation)
        assert bool(result.update_applied)
        assert float(result.metrics["bounding_factor"]) == 0.0
        np.testing.assert_allclose(
            result.weight_delta,
            jnp.asarray([1e15, 1e-5], dtype=jnp.float32),
            rtol=1e-6,
        )

    @pytest.mark.parametrize("kappa", [1e-38, 1e-40])
    def test_obgd_bounding_overflowing_total_respects_small_kappa(self, kappa: float) -> None:
        bounder = ObGDBounding(kappa=kappa)
        steps = (jnp.asarray([2e38, 2e38], dtype=jnp.float32),)
        bounded, scale = jax.jit(bounder.bound)(steps, jnp.float32(1.0), steps)
        values = np.asarray(steps[0], dtype=np.float64)
        expected_scale = 1.0 / max(float(np.float32(kappa)) * values.sum(), 1.0)
        np.testing.assert_allclose(bounded[0], values * expected_scale, rtol=1e-5)
        assert float(scale) == pytest.approx(expected_scale, rel=1e-5)

    def test_obgd_bounding_zero_kappa_with_overflowing_total_step_keeps_unit_scale(
        self,
    ) -> None:
        """ObGDBounding(kappa=0.0) must not evaluate 0.0 * inf = NaN when L1 sum overflows."""
        bounder = ObGDBounding(kappa=0.0)
        steps = (jnp.asarray([2e38, 2e38], dtype=jnp.float32),)
        bounded, scale = bounder.bound(
            steps,
            jnp.asarray(1.0, dtype=jnp.float32),
            (jnp.zeros(2, dtype=jnp.float32),),
        )
        assert float(scale) == 1.0
        chex.assert_trees_all_close(bounded[0], steps[0])


class TestAdaptiveObGDBounding:
    """Tests for the adaptive ObGD bounder."""

    def test_matches_obgd_scale_when_rms_below_one(self):
        """Small bounded steps should only receive the global ObGD scale."""
        bounder = AdaptiveObGDBounding(kappa=2.0)
        steps = (
            jnp.array([0.1, -0.2], dtype=jnp.float32),
            jnp.array([0.05], dtype=jnp.float32),
        )

        bounded, scale = bounder.bound(
            steps,
            jnp.array(1.0, dtype=jnp.float32),
            tuple(jnp.zeros_like(step) for step in steps),
        )

        total_step = sum(jnp.sum(jnp.abs(step)) for step in steps)
        expected_scale = 1.0 / jnp.maximum(2.0 * total_step, 1.0)
        assert scale == pytest.approx(float(expected_scale))
        for actual, step in zip(bounded, steps, strict=True):
            chex.assert_trees_all_close(actual, expected_scale * step)

    def test_rms_stage_reduces_large_bounded_steps(self):
        """RMS normalization should further shrink large post-ObGD steps."""
        bounder = AdaptiveObGDBounding(kappa=0.0, eps=0.0)
        steps = (
            jnp.array([3.0, 4.0], dtype=jnp.float32),
            jnp.array([0.0], dtype=jnp.float32),
        )

        bounded, scale = bounder.bound(
            steps,
            jnp.array(1.0, dtype=jnp.float32),
            tuple(jnp.zeros_like(step) for step in steps),
        )

        rms = jnp.sqrt((3.0**2 + 4.0**2) / 3.0)
        assert scale == pytest.approx(1.0)
        chex.assert_trees_all_close(bounded[0], steps[0] / rms)
        chex.assert_trees_all_close(bounded[1], steps[1] / rms)

    def test_large_finite_rms_stage_does_not_collapse(self):
        bounder = AdaptiveObGDBounding(kappa=0.0, eps=0.0)
        steps = (jnp.full((8,), 7e18, dtype=jnp.float32),)

        bounded, scale = bounder.bound(
            steps,
            jnp.asarray(1.0, dtype=jnp.float32),
            (jnp.zeros((8,), dtype=jnp.float32),),
        )

        assert float(scale) == 1.0
        np.testing.assert_allclose(bounded[0], jnp.ones((8,)), rtol=1e-6)

    def test_produces_finite_zero_steps(self):
        """Zero steps should remain finite and unchanged."""
        bounder = AdaptiveObGDBounding()
        steps = (jnp.zeros((3,), dtype=jnp.float32),)

        bounded, scale = bounder.bound(
            steps,
            jnp.array(0.0, dtype=jnp.float32),
            tuple(jnp.zeros_like(step) for step in steps),
        )

        assert scale == pytest.approx(1.0)
        chex.assert_tree_all_finite(bounded)
        chex.assert_trees_all_close(bounded[0], steps[0])


class TestIDBDParamState:
    """Tests for the IDBD per-parameter state (MLP path, Meyer adaptation)."""

    def test_init_for_shape_2d(self):
        """init_for_shape should create correct shapes for 2D weight matrix."""
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.001)
        state = optimizer.init_for_shape((32, 10))

        chex.assert_shape(state.log_step_sizes, (32, 10))
        chex.assert_shape(state.traces, (32, 10))
        chex.assert_trees_all_close(jnp.exp(state.log_step_sizes), jnp.full((32, 10), 0.01))
        chex.assert_trees_all_close(state.traces, jnp.zeros((32, 10)))
        assert state.meta_step_size == pytest.approx(0.001)

    def test_init_for_shape_1d(self):
        """init_for_shape should create correct shapes for 1D bias vector."""
        optimizer = IDBD(initial_step_size=0.05)
        state = optimizer.init_for_shape((16,))

        chex.assert_shape(state.log_step_sizes, (16,))
        chex.assert_shape(state.traces, (16,))
        chex.assert_trees_all_close(jnp.exp(state.log_step_sizes), jnp.full(16, 0.05))

    def test_update_from_gradient_shapes(self):
        """update_from_gradient should return correct shapes and finite values."""
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init_for_shape((32, 10))

        gradient = jnp.ones((32, 10)) * 0.1
        error = jnp.array(1.0)

        step, new_state = optimizer.update_from_gradient(state, gradient, error=error)

        chex.assert_shape(step, (32, 10))
        chex.assert_shape(new_state.log_step_sizes, (32, 10))
        chex.assert_shape(new_state.traces, (32, 10))
        chex.assert_tree_all_finite(step)
        chex.assert_tree_all_finite(new_state.log_step_sizes)
        chex.assert_tree_all_finite(new_state.traces)

    def test_update_from_gradient_infinite_z_does_not_poison_step_sizes(self):
        """The gradient path's meta-update has the same inf * 0 = NaN hole.

        z * traces with fresh zero traces and an inf gradient produced NaN
        past the clip, exactly like the linear path.
        """
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init_for_shape((4, 3))

        gradient = jnp.full((4, 3), jnp.inf, dtype=jnp.float32)
        step, poisoned = optimizer.update_from_gradient(state, gradient, error=jnp.array(1.0))
        del step
        assert bool(jnp.all(jnp.isfinite(poisoned.log_step_sizes)))
        chex.assert_trees_all_close(poisoned.log_step_sizes, state.log_step_sizes)

        finite_step, recovered = optimizer.update_from_gradient(
            poisoned, jnp.ones((4, 3)) * 0.1, error=jnp.array(1.0)
        )
        chex.assert_tree_all_finite(finite_step)
        chex.assert_tree_all_finite(recovered.log_step_sizes)

    def test_update_from_gradient_without_error(self):
        """update_from_gradient should work without error (trunk path)."""
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init_for_shape((16, 8))

        gradient = jnp.ones((16, 8)) * 0.1

        step, new_state = optimizer.update_from_gradient(state, gradient, error=None)

        chex.assert_shape(step, (16, 8))
        chex.assert_tree_all_finite(step)
        chex.assert_tree_all_finite(new_state.log_step_sizes)

    def test_h_trace_uses_loss_gradient_direction(self):
        """h-trace should accumulate in loss gradient direction (-error * z)."""
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.01)
        state = optimizer.init_for_shape((5,))

        z = jnp.ones(5)
        error = jnp.array(2.0)

        _, new_state = optimizer.update_from_gradient(state, z, error=error)

        # h should be alpha * (-error * z) = -0.01 * 2.0 * 1.0 = -0.02
        expected_h = -0.01 * 2.0 * jnp.ones(5)
        chex.assert_trees_all_close(new_state.traces, expected_h, atol=1e-6)

    def test_meta_update_uses_loss_gradient_correlation(self):
        """Meta-update should use (-error * z) * h, matching Meyer.

        Meyer's reference (idbd.py line 206) advances beta with
        ``meta_lr * grad * h`` where ``grad`` is the loss gradient, so a
        repeated identical error/gradient pair -- perfectly correlated
        successive loss gradients -- must GROW the step-size (Sutton 1992's
        defining property for the linear case z = x).
        """
        optimizer = IDBD(initial_step_size=0.1, meta_step_size=0.1)
        state = optimizer.init_for_shape((3,))

        z = jnp.ones(3)
        error = jnp.array(1.0)

        # Step 1: h starts at 0, so no meta-update
        _, state = optimizer.update_from_gradient(state, z, error=error)
        log_alpha_after_1 = state.log_step_sizes

        # Step 2: h = -alpha * error * z < 0, meta = (-error * z) * h > 0
        _, state = optimizer.update_from_gradient(state, z, error=error)
        log_alpha_after_2 = state.log_step_sizes

        assert jnp.all(log_alpha_after_2 > log_alpha_after_1)

    def test_meta_update_shrinks_on_alternating_errors(self):
        """Anti-correlated successive loss gradients must shrink step-sizes."""
        optimizer = IDBD(initial_step_size=0.1, meta_step_size=0.1)
        state = optimizer.init_for_shape((3,))
        z = jnp.ones(3)

        _, state = optimizer.update_from_gradient(state, z, error=jnp.array(1.0))
        log_alpha_after_1 = state.log_step_sizes
        _, state = optimizer.update_from_gradient(state, z, error=jnp.array(-1.0))
        log_alpha_after_2 = state.log_step_sizes

        assert jnp.all(log_alpha_after_2 < log_alpha_after_1)

    def test_step_size_adaptation_is_invariant_to_target_sign(self):
        """Relabelling y -> -y mirrors the problem; alphas must not change.

        The error path's step-size dynamics may depend only on gradient
        correlations, never on the arbitrary sign convention of the target
        (the linear ``update`` path already has this invariance).
        """
        optimizer = IDBD(initial_step_size=0.05, meta_step_size=0.05)
        errors = [0.7, -0.3, 1.1, 0.4, -0.9, 0.6]
        gradients = [
            jnp.array([1.0, -0.5], dtype=jnp.float32),
            jnp.array([0.3, 0.8], dtype=jnp.float32),
            jnp.array([-0.6, 0.2], dtype=jnp.float32),
        ] * 2

        state_pos = optimizer.init_for_shape((2,))
        state_neg = optimizer.init_for_shape((2,))
        for error, z in zip(errors, gradients, strict=True):
            _, state_pos = optimizer.update_from_gradient(
                state_pos, z, error=jnp.array(error, dtype=jnp.float32)
            )
            _, state_neg = optimizer.update_from_gradient(
                state_neg, z, error=jnp.array(-error, dtype=jnp.float32)
            )

        chex.assert_trees_all_close(
            state_pos.log_step_sizes, state_neg.log_step_sizes, atol=1e-7
        )
        chex.assert_trees_all_close(state_pos.traces, -state_neg.traces, atol=1e-7)

    def test_loss_grads_mode(self):
        """loss_grads h_decay_mode should produce finite results."""
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.01, h_decay_mode="loss_grads")
        state = optimizer.init_for_shape((8, 4))

        gradient = jnp.ones((8, 4)) * 0.1
        error = jnp.array(2.0)

        step, new_state = optimizer.update_from_gradient(state, gradient, error=error)

        chex.assert_tree_all_finite(step)
        chex.assert_tree_all_finite(new_state.log_step_sizes)

    def test_invalid_h_decay_mode_raises(self):
        """Invalid h_decay_mode should raise ValueError."""
        with pytest.raises(ValueError, match="Invalid h_decay_mode"):
            IDBD(h_decay_mode="invalid")

    def test_vmap_compatible(self):
        """update_from_gradient should work with jax.vmap."""
        import jax

        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.01)

        state = optimizer.init_for_shape((8, 4))
        batched_state = jax.tree.map(lambda x: jnp.stack([x, x, x]), state)

        gradient = jnp.ones((3, 8, 4)) * 0.1
        error = jnp.ones(3)

        def single_update(s, g, e):
            return optimizer.update_from_gradient(s, g, error=e)

        batched_step, batched_new_state = jax.vmap(single_update)(batched_state, gradient, error)

        chex.assert_shape(batched_step, (3, 8, 4))
        chex.assert_tree_all_finite(batched_step)

    def test_to_config_default_mode(self):
        """to_config should omit h_decay_mode when default."""
        optimizer = IDBD(initial_step_size=0.01, meta_step_size=0.01)
        config = optimizer.to_config()
        assert "h_decay_mode" not in config

    def test_to_config_non_default_mode(self):
        """to_config should include h_decay_mode when non-default."""
        optimizer = IDBD(h_decay_mode="loss_grads")
        config = optimizer.to_config()
        assert config["h_decay_mode"] == "loss_grads"


class TestOptimizerComparison:
    """Integration tests comparing LMS, IDBD, and Autostep behavior."""

    def test_all_optimizers_produce_valid_updates(self, sample_observation):
        """All optimizers should produce finite, non-zero updates."""
        lms = LMS(step_size=0.01)
        idbd = IDBD(initial_step_size=0.01)
        autostep = Autostep(initial_step_size=0.01)
        obgd = ObGD(step_size=0.01)

        lms_state = lms.init(len(sample_observation))
        idbd_state = idbd.init(len(sample_observation))
        autostep_state = autostep.init(len(sample_observation))
        obgd_state = obgd.init(len(sample_observation))

        error = jnp.array(1.0)

        lms_result = lms.update(lms_state, error, sample_observation)
        idbd_result = idbd.update(idbd_state, error, sample_observation)
        autostep_result = autostep.update(autostep_state, error, sample_observation)
        obgd_result = obgd.update(obgd_state, error, sample_observation)

        # All should produce finite updates
        chex.assert_tree_all_finite(lms_result.weight_delta)
        chex.assert_tree_all_finite(idbd_result.weight_delta)
        chex.assert_tree_all_finite(autostep_result.weight_delta)
        chex.assert_tree_all_finite(obgd_result.weight_delta)

        # All should produce non-zero updates for non-zero error
        assert jnp.any(lms_result.weight_delta != 0)
        assert jnp.any(idbd_result.weight_delta != 0)
        assert jnp.any(autostep_result.weight_delta != 0)
        assert jnp.any(obgd_result.weight_delta != 0)


class TestSupportedForMLP:
    """Construction-time capability check for the per-parameter MLP path."""

    def test_lms_idbd_autostep_support_mlp(self):
        assert LMS(step_size=0.01).supported_for_mlp()
        assert IDBD().supported_for_mlp()
        assert Autostep().supported_for_mlp()

    def test_obgd_and_gtd_do_not_support_mlp(self):
        assert not ObGD().supported_for_mlp()
        assert not AutostepGTDLambda().supported_for_mlp()

    def test_unsupported_optimizers_still_raise_not_implemented(self):
        optimizer = ObGD()

        with pytest.raises(NotImplementedError):
            optimizer.init_for_shape((3, 2))
        with pytest.raises(NotImplementedError):
            optimizer.update_from_gradient(None, jnp.zeros(3))

    def test_capability_matches_hook_availability(self):
        """supported_for_mlp() is exactly 'both shape-generic hooks work'."""
        for optimizer in (LMS(step_size=0.01), IDBD(), Autostep()):
            state = optimizer.init_for_shape((2, 3))
            step, _ = optimizer.update_from_gradient(state, jnp.ones((2, 3)))
            assert optimizer.supported_for_mlp()
            assert step.shape == (2, 3)


def test_optimizers_init_integer_and_shape_validation() -> None:
    lms = LMS(step_size=0.01)
    idbd = IDBD(initial_step_size=0.01)
    autostep = Autostep(initial_step_size=0.01)

    with pytest.raises(ValueError, match="feature_dim"):
        lms.init(feature_dim=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="feature_dim"):
        idbd.init(feature_dim=4.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="feature_dim"):
        autostep.init(feature_dim=0)

    with pytest.raises(ValueError, match="shape"):
        lms.init_for_shape(shape=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        idbd.init_for_shape(shape=(True, 4))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        autostep.init_for_shape(shape=(4, 0))

    s_lms = lms.init(feature_dim=np.int32(4))
    s_idbd = idbd.init(feature_dim=np.int64(4))
    s_auto = autostep.init(feature_dim=np.int32(4))
    assert float(s_lms.step_size) == pytest.approx(0.01)
    assert s_idbd.traces.shape == (4,)
    assert s_auto.traces.shape == (4,)

    s_lms_p = lms.init_for_shape(shape=(np.int32(4), np.int64(8)))
    s_idbd_p = idbd.init_for_shape(shape=(np.int32(4), np.int64(8)))
    s_auto_p = autostep.init_for_shape(shape=(np.int32(4), np.int64(8)))
    assert float(s_lms_p.step_size) == pytest.approx(0.01)
    assert s_idbd_p.traces.shape == (4, 8)
    assert s_auto_p.traces.shape == (4, 8)


@pytest.mark.parametrize(
    ("optimizer", "array_field"),
    [
        (AutostepGTDLambda(), "step_sizes"),
        (ObGD(), "traces"),
        (TDIDBD(), "log_step_sizes"),
        (AutoTDIDBD(), "log_step_sizes"),
    ],
)
def test_all_vector_optimizer_initializers_reject_hostile_dimensions(
    optimizer: object,
    array_field: str,
) -> None:
    class HostileInt(int):
        def __index__(self) -> int:
            raise AssertionError("index hook executed")

    with pytest.raises(ValueError, match="feature_dim"):
        optimizer.init(HostileInt(4))  # type: ignore[attr-defined]
    state = optimizer.init(np.int64(4))  # type: ignore[attr-defined]
    assert getattr(state, array_field).shape == (4,)


def test_optimizer_state_allocations_are_preflighted_at_exact_byte_bounds() -> None:
    float32_scalar_limit = _INT32_MAX // 4
    idbd_last = (float32_scalar_limit - 3) // 2
    with pytest.raises(ValueError, match="IDBD state byte count"):
        IDBD().init(idbd_last + 1)

    autostep_last = (float32_scalar_limit - 5) // 3
    with pytest.raises(ValueError, match="Autostep state byte count"):
        Autostep().init(autostep_last + 1)

    gtd_last = (float32_scalar_limit - 7) // 4
    with pytest.raises(ValueError, match="AutostepGTDLambda state byte count"):
        AutostepGTDLambda().init(gtd_last + 1)

    obgd_last = float32_scalar_limit - 5
    with pytest.raises(ValueError, match="ObGD state byte count"):
        ObGD().init(obgd_last + 1)

    td_last = (float32_scalar_limit - 6) // 3
    with pytest.raises(ValueError, match="TDIDBD state byte count"):
        TDIDBD().init(td_last + 1)

    auto_td_last = (float32_scalar_limit - 8) // 4
    with pytest.raises(ValueError, match="AutoTDIDBD state byte count"):
        AutoTDIDBD().init(auto_td_last + 1)


def test_optimizer_parameter_shape_products_are_preflighted_without_allocation() -> None:
    with pytest.raises(ValueError, match="IDBD parameter state (scalar|byte) count"):
        IDBD().init_for_shape((50_000, 50_000))
    with pytest.raises(ValueError, match="Autostep parameter state (scalar|byte) count"):
        Autostep().init_for_shape((50_000, 50_000))


@pytest.mark.parametrize(
    ("optimizer", "expected_scalars"),
    [
        (IDBD(), 2 * 4 + 3),
        (Autostep(), 3 * 4 + 5),
        (AutostepGTDLambda(), 4 * 4 + 7),
        (ObGD(), 4 + 5),
        (TDIDBD(), 3 * 4 + 6),
        (AutoTDIDBD(), 4 * 4 + 8),
    ],
)
def test_optimizer_vector_state_resource_formulas_are_exact(
    optimizer: object,
    expected_scalars: int,
) -> None:
    state = optimizer.init(4)  # type: ignore[attr-defined]
    assert sum(int(leaf.size) for leaf in jax.tree.leaves(state)) == expected_scalars
    assert sum(int(leaf.nbytes) for leaf in jax.tree.leaves(state)) == 4 * expected_scalars
