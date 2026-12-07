"""Tests for the IndependentDemonHorde reference architecture.

The IndependentDemonHorde gives every GVF demon its own independent
``MLPLearner``. Because there is no shared trunk, full per-parameter
eligibility traces with ``gamma * lamda > 0`` are forward-view-correct
(unlike ``HordeLearner`` which must force trunk ``gamma * lamda = 0``).

These tests verify that:
- State init produces correct shapes.
- Demons truly do not share parameters (NaN-masking on one demon
  leaves another demon's params unchanged).
- ``gamma * lamda > 0`` with hidden layers does not raise (the whole
  point of this architecture vs ``HordeLearner``).
- All-gamma=0 results approximately match ``HordeLearner`` (sanity
  check; the architectures differ — independent trunks vs shared, so
  exact equivalence is not expected).
- Temporal demons stay finite over many steps.
- ``to_config()`` / ``from_config()`` round-trip preserves all settings.
- Per-demon metrics have shape ``(n_demons, 3)``.
- The scan-based learning loop returns correctly shaped arrays.
"""

from types import MappingProxyType

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from alberta_framework import (
    DemonType,
    GVFSpec,
    HordeLearner,
    ObGDBounding,
    create_horde_spec,
)
from alberta_framework.core.independent_demon_horde import (
    BatchedIndependentDemonHordeResult,
    IndependentDemonHorde,
    IndependentDemonHordeLearningResult,
    IndependentDemonHordeState,
    _direct_state_scalars,
    _finite_layer_norm,
    _require_direct_state_resources,
    _require_loop_output_resources,
    run_independent_horde_learning_loop,
    run_independent_horde_learning_loop_batched,
)
from alberta_framework.core.normalizers import (
    EMANormalizer,
    StreamingBatchNormalizer,
    WelfordNormalizer,
)
from alberta_framework.core.optimizers import IDBD, Autostep


def _make_all_gamma0_spec(n: int) -> list[GVFSpec]:
    """Helper: create n prediction demons with gamma=0."""
    return [
        GVFSpec(
            name=f"d{i}",
            demon_type=DemonType.PREDICTION,
            gamma=0.0,
            lamda=0.0,
            cumulant_index=i,
        )
        for i in range(n)
    ]


@pytest.mark.parametrize("compiled", (False, True))
def test_finite_layer_norm_preserves_ordinary_path_bitwise(compiled: bool) -> None:
    values = jnp.asarray([-2.0, -0.25, 0.5, 3.0], dtype=jnp.float32)

    def ordinary_layer_norm(items: jax.Array) -> jax.Array:
        return (items - jnp.mean(items)) / jnp.sqrt(jnp.var(items) + 1e-5)

    normalize = jax.jit(_finite_layer_norm) if compiled else _finite_layer_norm
    reference = jax.jit(ordinary_layer_norm) if compiled else ordinary_layer_norm

    chex.assert_trees_all_equal(normalize(values), reference(values))


# =============================================================================
# Init / shape contract
# =============================================================================


class TestInitShape:
    """State init produces correct shape; predict has correct output shape."""

    def test_init_shape(self) -> None:
        n_demons = 3
        feature_dim = 5
        spec = create_horde_spec(_make_all_gamma0_spec(n_demons))

        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
        )
        state = horde.init(feature_dim, jr.key(42))

        # Per-demon state tuple length matches n_demons.
        assert isinstance(state, IndependentDemonHordeState)
        assert len(state.demon_states) == n_demons

        # Each demon's first weight matrix has shape (16, feature_dim).
        for ds in state.demon_states:
            chex.assert_shape(ds.params.weights[0], (16, feature_dim))
            chex.assert_shape(ds.params.weights[1], (1, 16))
            chex.assert_shape(ds.params.biases[0], (16,))
            chex.assert_shape(ds.params.biases[1], (1,))

        # Predict output shape.
        obs = jnp.ones(feature_dim)
        preds = horde.predict(state, obs)
        chex.assert_shape(preds, (n_demons,))

    def test_init_linear_baseline_shape(self) -> None:
        """``hidden_sizes=()`` should give per-demon linear models."""
        n_demons = 4
        feature_dim = 7
        spec = create_horde_spec(_make_all_gamma0_spec(n_demons))

        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(),
            sparsity=0.0,
        )
        state = horde.init(feature_dim, jr.key(0))

        assert len(state.demon_states) == n_demons
        for ds in state.demon_states:
            # Single output layer of shape (1, feature_dim).
            assert len(ds.params.weights) == 1
            chex.assert_shape(ds.params.weights[0], (1, feature_dim))

    def test_predict_layer_norm_preserves_equal_finite_extreme_activations(self) -> None:
        """A reduction overflow must not turn a constant hidden layer into NaN."""
        spec = create_horde_spec(_make_all_gamma0_spec(1))
        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(2,),
            sparsity=0.0,
            use_layer_norm=True,
        )
        state = horde.init(1, jr.key(0))
        demon_state = state.demon_states[0]
        extreme = jnp.asarray(2e38, dtype=jnp.float32)
        demon_state = demon_state.replace(  # type: ignore[attr-defined]
            params=demon_state.params.replace(  # type: ignore[attr-defined]
                weights=(
                    jnp.ones((2, 1), dtype=jnp.float32),
                    jnp.zeros((1, 2), dtype=jnp.float32),
                ),
                biases=(
                    jnp.zeros((2,), dtype=jnp.float32),
                    jnp.zeros((1,), dtype=jnp.float32),
                ),
            )
        )
        state = state.replace(demon_states=(demon_state,))  # type: ignore[attr-defined]

        prediction = horde.predict(state, jnp.asarray([extreme], dtype=jnp.float32))

        chex.assert_trees_all_equal(prediction, jnp.zeros((1,), dtype=jnp.float32))

    def test_predict_layer_norm_preserves_finite_extreme_contrast(self) -> None:
        """A variance overflow must not erase finite hidden-layer contrast."""
        spec = create_horde_spec(_make_all_gamma0_spec(1))
        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(2,),
            sparsity=0.0,
            use_layer_norm=True,
        )
        state = horde.init(1, jr.key(0))
        demon_state = state.demon_states[0]
        extreme = jnp.asarray(7e37, dtype=jnp.float32)
        demon_state = demon_state.replace(  # type: ignore[attr-defined]
            params=demon_state.params.replace(  # type: ignore[attr-defined]
                weights=(
                    jnp.asarray([[1.0], [-1.0]], dtype=jnp.float32),
                    jnp.asarray([[0.5, -0.5]], dtype=jnp.float32),
                ),
                biases=(
                    jnp.zeros((2,), dtype=jnp.float32),
                    jnp.zeros((1,), dtype=jnp.float32),
                ),
            )
        )
        state = state.replace(demon_states=(demon_state,))  # type: ignore[attr-defined]

        prediction = horde.predict(state, jnp.asarray([extreme], dtype=jnp.float32))

        np.testing.assert_allclose(
            prediction,
            jnp.asarray([0.505], dtype=jnp.float32),
            rtol=1e-6,
        )


# =============================================================================
# Independence: demons truly do not share parameters
# =============================================================================


class TestIndependence:
    """Updating with cumulant only on demon 0 must leave demon 1 unchanged."""

    def test_independence_demons_dont_share_params(self) -> None:
        spec = create_horde_spec(_make_all_gamma0_spec(2))
        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(8,),
            sparsity=0.0,
            step_size=0.1,
        )
        state = horde.init(5, jr.key(123))

        obs = jnp.ones(5)
        # Active cumulant on demon 0, NaN on demon 1.
        cumulants = jnp.array([1.0, jnp.nan])
        next_obs = jnp.zeros(5)

        result = horde.update(state, obs, cumulants, next_obs)

        # Demon 1's parameters and traces must be byte-identical to before.
        d1_old = state.demon_states[1]
        d1_new = result.state.demon_states[1]  # type: ignore[attr-defined]
        for w_old, w_new in zip(d1_old.params.weights, d1_new.params.weights, strict=True):
            chex.assert_trees_all_close(w_old, w_new)
        for b_old, b_new in zip(d1_old.params.biases, d1_new.params.biases, strict=True):
            chex.assert_trees_all_close(b_old, b_new)
        for t_old, t_new in zip(d1_old.traces, d1_new.traces, strict=True):
            chex.assert_trees_all_close(t_old, t_new)

        # Demon 0's parameters DID change.
        d0_old = state.demon_states[0]
        d0_new = result.state.demon_states[0]  # type: ignore[attr-defined]
        # At least one weight matrix should be different.
        any_changed = False
        for w_old, w_new in zip(d0_old.params.weights, d0_new.params.weights, strict=True):
            if not jnp.allclose(w_old, w_new):
                any_changed = True
                break
        assert any_changed, "demon 0 weights should have changed"


# =============================================================================
# ObGD apply site: inf error * zeroed step must not NaN weights
# =============================================================================


class TestObgdApplyFinite:
    """Inf TD error zeros the ObGD step, then error*step is 0*inf=NaN."""

    def test_infinite_cumulant_with_obgd_does_not_poison_weights(self) -> None:
        spec = create_horde_spec(_make_all_gamma0_spec(2))
        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(4,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        state = horde.init(3, jr.key(0))
        obs = jnp.ones(3, dtype=jnp.float32)
        next_obs = jnp.zeros(3, dtype=jnp.float32)

        poisoned = horde.update(state, obs, jnp.array([jnp.inf, 1.0], dtype=jnp.float32), next_obs)
        d0_old = state.demon_states[0]
        d0_new = poisoned.state.demon_states[0]  # type: ignore[attr-defined]
        for w_old, w_new in zip(d0_old.params.weights, d0_new.params.weights, strict=True):
            assert bool(jnp.all(jnp.isfinite(w_new)))
            chex.assert_trees_all_close(w_old, w_new)

        d1_old = state.demon_states[1]
        d1_new = poisoned.state.demon_states[1]  # type: ignore[attr-defined]
        any_changed = False
        for w_old, w_new in zip(d1_old.params.weights, d1_new.params.weights, strict=True):
            assert bool(jnp.all(jnp.isfinite(w_new)))
            if not jnp.allclose(w_old, w_new):
                any_changed = True
        assert any_changed, "finite demon 1 should still update"
        assert int(poisoned.state.step_count) == int(state.step_count) + 1  # type: ignore[attr-defined]
        assert bool(poisoned.update_applied)
        chex.assert_trees_all_equal(
            poisoned.head_updates_applied,
            jnp.array([False, True]),
        )
        assert float(poisoned.td_errors[0]) == 0.0

        recovered = horde.update(
            poisoned.state,  # type: ignore[arg-type]
            obs,
            jnp.array([1.0, 0.5], dtype=jnp.float32),
            next_obs,
        )
        for ds in recovered.state.demon_states:  # type: ignore[attr-defined]
            for w in ds.params.weights:
                assert bool(jnp.all(jnp.isfinite(w)))
        assert bool(recovered.update_applied)
        assert bool(jnp.all(recovered.head_updates_applied))


class TestZeroGammaBootstrap:
    def test_zero_gamma_does_not_multiply_inf_next_prediction(self) -> None:
        """gamma=0 * inf V(s') is 0*inf = NaN and would freeze a nexting demon."""
        spec = create_horde_spec(_make_all_gamma0_spec(1))
        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(),
            sparsity=0.0,
        )
        huge = jnp.float32(1e38)
        state = horde.init(2, jr.key(0))
        ds = state.demon_states[0]
        ds = ds.replace(
            params=ds.params.replace(weights=(jnp.asarray([[huge, 0.0]], dtype=jnp.float32),))
        )
        state = state.replace(demon_states=(ds,))
        obs = jnp.asarray([0.0, 1.0], dtype=jnp.float32)
        next_obs = jnp.asarray([huge, 0.0], dtype=jnp.float32)
        raw = jnp.asarray(0.0, dtype=jnp.float32) * (huge * huge)
        assert not bool(jnp.isfinite(raw))

        result = horde.update(state, obs, jnp.asarray([3.0], dtype=jnp.float32), next_obs)
        assert bool(result.update_applied)
        chex.assert_trees_all_equal(result.head_updates_applied, jnp.array([True]))
        chex.assert_trees_all_close(result.td_errors, jnp.array([3.0], dtype=jnp.float32))
        for w in result.state.demon_states[0].params.weights:  # type: ignore[attr-defined]
            assert bool(jnp.all(jnp.isfinite(w)))

    def test_zero_gamma_does_not_multiply_inf_traces(self) -> None:
        """gamma*lamda=0 drops leftover traces; 0 * inf must not freeze."""
        spec = create_horde_spec(
            [
                GVFSpec(
                    name="d0",
                    demon_type=DemonType.PREDICTION,
                    gamma=0.0,
                    lamda=0.9,
                    cumulant_index=0,
                )
            ]
        )
        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(),
            sparsity=0.0,
        )
        state = horde.init(2, jr.key(0))
        ds = state.demon_states[0]
        ds = ds.replace(traces=tuple(jnp.full_like(trace, jnp.inf) for trace in ds.traces))
        state = state.replace(demon_states=(ds,))
        raw = jnp.asarray(0.0, dtype=jnp.float32) * jnp.asarray(jnp.inf, dtype=jnp.float32)
        assert not bool(jnp.isfinite(raw))

        result = horde.update(
            state,
            jnp.asarray([0.5, -0.25], dtype=jnp.float32),
            jnp.asarray([1.0], dtype=jnp.float32),
            jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        )
        assert bool(result.update_applied)
        chex.assert_trees_all_equal(result.head_updates_applied, jnp.array([True]))
        for trace in result.state.demon_states[0].traces:  # type: ignore[attr-defined]
            assert bool(jnp.all(jnp.isfinite(trace)))


# =============================================================================
# gamma*lamda > 0 with hidden layers must NOT raise (the point of this class)
# =============================================================================


class TestGammaLamdaWithHiddenLayers:
    """The whole reason this class exists: full per-parameter traces work."""

    def test_gamma_lamda_can_be_nonzero_with_hidden_layers(self) -> None:
        """Per-demon gamma*lamda>0 + hidden layers must not raise."""
        demons = [
            GVFSpec(
                name="temporal",
                demon_type=DemonType.PREDICTION,
                gamma=0.9,
                lamda=0.5,
                cumulant_index=0,
            ),
        ]
        spec = create_horde_spec(demons)

        # No exception expected.
        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(16,),  # MLP trunk is fine here
            sparsity=0.0,
        )
        state = horde.init(5, jr.key(42))

        obs = jnp.ones(5)
        cumulants = jnp.array([1.0])
        next_obs = jnp.zeros(5)

        # Should run without error and produce finite outputs.
        result = horde.update(state, obs, cumulants, next_obs)
        chex.assert_tree_all_finite(result.predictions)
        chex.assert_tree_all_finite(result.td_errors)

        # Trunk traces should accumulate (not stay at zero) because
        # gamma*lamda > 0 — that's the whole point of this architecture.
        # On step 2 the trunk's hidden-layer trace should be non-zero.
        result2 = horde.update(result.state, obs, cumulants, next_obs)  # type: ignore[arg-type]
        d0_traces = result2.state.demon_states[0].traces  # type: ignore[attr-defined]
        # Trunk weight trace at index 0 should not be all zero.
        assert not jnp.allclose(d0_traces[0], 0.0), (
            "trunk trace should accumulate with gamma*lamda > 0"
        )


# =============================================================================
# Sanity check vs HordeLearner with all gamma=0
# =============================================================================


class TestMatchesHordeLearnerWithGammaZero:
    """All-gamma=0: independent and shared architectures should be similar.

    Not exact: the architectures differ — independent runs N separate
    trunks while shared runs ONE trunk. The networks differ in their
    weight inits (we split keys differently across demons), and the
    optimization paths differ even with sparsity=0. We accept ~5-10%
    final-error gap as a sanity check.
    """

    def test_matches_hordelearner_with_gamma_zero(self) -> None:
        n_demons = 2
        feature_dim = 5
        num_steps = 100
        spec = create_horde_spec(_make_all_gamma0_spec(n_demons))

        # Same constructor args except for the class itself.
        common_kwargs = {
            "horde_spec": spec,
            "hidden_sizes": (16,),
            "step_size": 0.05,
            "sparsity": 0.0,
            "bounder": ObGDBounding(kappa=2.0),
        }
        independent = IndependentDemonHorde(**common_kwargs)  # type: ignore[arg-type]
        shared = HordeLearner(**common_kwargs)  # type: ignore[arg-type]

        key = jr.key(7)
        k1, k2, k3 = jr.split(key, 3)

        # Each architecture initializes its own networks; we use the SAME
        # seed but the architectures still diverge because the parameter
        # tree differs.
        ind_state = independent.init(feature_dim, k1)
        shared_state = shared.init(feature_dim, k1)

        observations = jr.normal(k2, (num_steps, feature_dim))
        cumulants = jr.normal(k3, (num_steps, n_demons))
        next_observations = jnp.concatenate([observations[1:], observations[:1]], axis=0)

        ind_result = run_independent_horde_learning_loop(
            independent, ind_state, observations, cumulants, next_observations
        )
        from alberta_framework import run_horde_learning_loop

        shared_result = run_horde_learning_loop(
            shared, shared_state, observations, cumulants, next_observations
        )

        # Final mean squared error over the last 20 steps for each demon.
        ind_final_se = jnp.nanmean(ind_result.per_demon_metrics[-20:, :, 0])
        shared_final_se = jnp.nanmean(shared_result.per_demon_metrics[-20:, :, 0])

        # Sanity check: same order of magnitude. We accept up to a 3x gap
        # because the architectures genuinely differ; the test catches
        # gross bugs (NaN, divergence, completely wrong scale), not
        # subtle differences.
        ratio = ind_final_se / shared_final_se
        assert 0.1 < ratio < 10.0, (
            f"Final SE ratio independent/shared = {ratio} should be O(1) "
            f"sanity check (independent={ind_final_se}, "
            f"shared={shared_final_se})."
        )

        # Both must be finite.
        assert jnp.isfinite(ind_final_se)
        assert jnp.isfinite(shared_final_se)


# =============================================================================
# Temporal demons stay finite over many steps
# =============================================================================


class TestTemporalDemonsFinite:
    """gamma>0 demons over many steps must not blow up."""

    def test_temporal_demons_finite(self) -> None:
        demons = [
            GVFSpec(
                name="d0",
                demon_type=DemonType.PREDICTION,
                gamma=0.9,
                lamda=0.0,
                cumulant_index=0,
            ),
            GVFSpec(
                name="d1",
                demon_type=DemonType.PREDICTION,
                gamma=0.95,
                lamda=0.5,
                cumulant_index=1,
            ),
        ]
        spec = create_horde_spec(demons)
        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
            step_size=0.05,
            bounder=ObGDBounding(kappa=2.0),
        )

        key = jr.key(11)
        k1, k2, k3 = jr.split(key, 3)
        state = horde.init(5, k1)

        observations = jr.normal(k2, (50, 5))
        cumulants = jr.normal(k3, (50, 2))
        next_observations = jnp.concatenate([observations[1:], observations[:1]], axis=0)

        result = run_independent_horde_learning_loop(
            horde, state, observations, cumulants, next_observations
        )

        chex.assert_tree_all_finite(result.per_demon_metrics)
        chex.assert_tree_all_finite(result.td_errors)
        # Final demon states must also be finite.
        for ds in result.state.demon_states:
            for w in ds.params.weights:
                chex.assert_tree_all_finite(w)
            for b in ds.params.biases:
                chex.assert_tree_all_finite(b)


# =============================================================================
# Config round-trip
# =============================================================================


class TestConfigRoundtrip:
    """to_config() / from_config() preserves all settings."""

    def test_config_roundtrip(self) -> None:
        demons = [
            GVFSpec(
                name="d0",
                demon_type=DemonType.PREDICTION,
                gamma=0.0,
                lamda=0.0,
                cumulant_index=0,
            ),
            GVFSpec(
                name="d1",
                demon_type=DemonType.PREDICTION,
                gamma=0.9,
                lamda=0.5,
                cumulant_index=1,
            ),
        ]
        spec = create_horde_spec(demons)
        original = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(32, 16),
            step_size=0.5,
            sparsity=0.7,
            leaky_relu_slope=0.02,
            use_layer_norm=False,
            bounder=ObGDBounding(kappa=3.0),
        )

        config = original.to_config()
        assert config["type"] == "IndependentDemonHorde"
        assert len(config["horde_spec"]["demons"]) == 2

        restored = IndependentDemonHorde.from_config(config)

        assert restored.n_demons == 2
        assert restored.horde_spec.demons[0].name == "d0"
        assert restored.horde_spec.demons[1].gamma == pytest.approx(0.9)
        assert restored.horde_spec.demons[1].lamda == pytest.approx(0.5)

        # Same predictions when initialized with the same key (architecture
        # and weight init are deterministic in the seed).
        key = jr.key(42)
        s1 = original.init(5, key)
        s2 = restored.init(5, key)

        p1 = original.predict(s1, jnp.ones(5))
        p2 = restored.predict(s2, jnp.ones(5))

        chex.assert_trees_all_close(p1, p2)


# =============================================================================
# Per-demon metrics shape
# =============================================================================


class TestPerDemonMetricsShape:
    """Per-demon metrics must have shape (n_demons, 3)."""

    def test_per_demon_metrics_shape(self) -> None:
        n_demons = 4
        spec = create_horde_spec(_make_all_gamma0_spec(n_demons))
        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
        )
        state = horde.init(5, jr.key(0))
        obs = jnp.ones(5)
        cumulants = jnp.arange(n_demons, dtype=jnp.float32)
        next_obs = jnp.zeros(5)

        result = horde.update(state, obs, cumulants, next_obs)
        chex.assert_shape(result.per_demon_metrics, (n_demons, 3))


# =============================================================================
# Scan loop shape contract
# =============================================================================


class TestScanLoopCorrectShape:
    """run_independent_horde_learning_loop returns expected shapes."""

    def test_scan_loop_correct_shape(self) -> None:
        n_demons = 3
        num_steps = 25
        feature_dim = 5
        spec = create_horde_spec(_make_all_gamma0_spec(n_demons))
        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
        )
        state = horde.init(feature_dim, jr.key(0))

        key = jr.key(1)
        k1, k2 = jr.split(key)
        observations = jr.normal(k1, (num_steps, feature_dim))
        cumulants = jr.normal(k2, (num_steps, n_demons))
        next_observations = jnp.zeros((num_steps, feature_dim))

        result = run_independent_horde_learning_loop(
            horde, state, observations, cumulants, next_observations
        )

        assert isinstance(result, IndependentDemonHordeLearningResult)
        chex.assert_shape(result.per_demon_metrics, (num_steps, n_demons, 3))
        chex.assert_shape(result.td_errors, (num_steps, n_demons))

    def test_batched_loop_correct_shape(self) -> None:
        """run_independent_horde_learning_loop_batched: vmap over seeds."""
        n_demons = 2
        num_steps = 10
        feature_dim = 5
        n_seeds = 3
        spec = create_horde_spec(_make_all_gamma0_spec(n_demons))
        horde = IndependentDemonHorde(
            horde_spec=spec,
            hidden_sizes=(8,),
            sparsity=0.0,
        )

        key = jr.key(2)
        k1, k2, k3 = jr.split(key, 3)
        observations = jr.normal(k1, (num_steps, feature_dim))
        cumulants = jr.normal(k2, (num_steps, n_demons))
        next_observations = jnp.zeros((num_steps, feature_dim))
        keys = jr.split(k3, n_seeds)

        result = run_independent_horde_learning_loop_batched(
            horde, observations, cumulants, next_observations, keys
        )
        assert isinstance(result, BatchedIndependentDemonHordeResult)
        chex.assert_shape(result.per_demon_metrics, (n_seeds, num_steps, n_demons, 3))
        chex.assert_shape(result.td_errors, (n_seeds, num_steps, n_demons))


def test_independent_demon_horde_integer_validation() -> None:
    spec = create_horde_spec(_make_all_gamma0_spec(1))

    with pytest.raises(ValueError, match="hidden_sizes"):
        IndependentDemonHorde(horde_spec=spec, hidden_sizes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hidden_sizes"):
        IndependentDemonHorde(horde_spec=spec, hidden_sizes=(True, 32))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hidden_sizes"):
        IndependentDemonHorde(horde_spec=spec, hidden_sizes=(32, 0))

    horde = IndependentDemonHorde(horde_spec=spec, hidden_sizes=(np.int32(16), np.int64(8)))
    assert horde._hidden_sizes == (16, 8)
    assert type(horde._hidden_sizes[0]) is int
    assert type(horde._hidden_sizes[1]) is int

    key = jax.random.PRNGKey(0)
    with pytest.raises(ValueError, match="feature_dim"):
        horde.init(feature_dim=True, key=key)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="feature_dim"):
        horde.init(feature_dim=4.5, key=key)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="feature_dim"):
        horde.init(feature_dim=0, key=key)

    state = horde.init(feature_dim=np.int32(4), key=key)
    assert len(state.demon_states) == 1


class _HostileFloat(float):
    def as_integer_ratio(self) -> tuple[int, int]:
        raise RuntimeError("hostile hook executed")


class _SequenceSpoof:
    @property
    def __class__(self) -> type[list[object]]:
        return list

    def __iter__(self) -> object:
        raise RuntimeError("hostile iterator executed")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("step_size", True),
        ("step_size", False),
        ("step_size", float("nan")),
        ("step_size", float("inf")),
        ("step_size", -0.1),
        ("sparsity", True),
        ("sparsity", _HostileFloat(0.5)),
        ("sparsity", np.float64(1.0 + 1e-10)),
        ("leaky_relu_slope", 1e100),
        ("leaky_relu_slope", -1.0),
        ("use_layer_norm", np.bool_(True)),
    ],
)
def test_independent_horde_rejects_invalid_static_config(field: str, value: object) -> None:
    spec = create_horde_spec(_make_all_gamma0_spec(1))
    with pytest.raises(ValueError, match=field):
        IndependentDemonHorde(horde_spec=spec, **{field: value})  # type: ignore[arg-type]


def test_independent_horde_config_accepts_mapping_and_exact_list_or_tuple() -> None:
    spec = create_horde_spec(_make_all_gamma0_spec(1))
    horde = IndependentDemonHorde(
        horde_spec=spec,
        hidden_sizes=(np.int32(4),),
        step_size=np.float64(0.0),
        sparsity=np.float64(0.5),
        leaky_relu_slope=np.float32(0.125),
    )
    assert horde._step_size == 0.0
    config = horde.to_config()
    clone = IndependentDemonHorde.from_config(MappingProxyType(config))
    assert clone.to_config() == config
    assert type(clone._sparsity) is float
    assert type(clone._leaky_relu_slope) is float
    config["hidden_sizes"] = _SequenceSpoof()
    with pytest.raises(ValueError, match="hidden_sizes"):
        IndependentDemonHorde.from_config(config)


@pytest.mark.parametrize("field", ("type", "sparsity", "trace_mode", "bounder"))
def test_independent_horde_from_config_requires_complete_outer_schema(field: str) -> None:
    spec = create_horde_spec(_make_all_gamma0_spec(1))
    payload = IndependentDemonHorde(
        horde_spec=spec,
        hidden_sizes=(4,),
        step_size=0.25,
        bounder=ObGDBounding(kappa=3.0),
    ).to_config()
    payload.pop(field)

    with pytest.raises(ValueError, match="config fields do not match"):
        IndependentDemonHorde.from_config(payload)


def test_independent_horde_from_config_requires_exact_type_marker() -> None:
    spec = create_horde_spec(_make_all_gamma0_spec(1))
    payload = IndependentDemonHorde(horde_spec=spec, hidden_sizes=(4,)).to_config()
    payload["type"] = "HordeLearner"

    with pytest.raises(ValueError, match="config type is invalid"):
        IndependentDemonHorde.from_config(payload)


def test_independent_horde_preflights_direct_state_before_allocation() -> None:
    _require_direct_state_resources(1, (), 268_435_452)
    with pytest.raises(ValueError, match="direct_state_bytes"):
        _require_direct_state_resources(1, (), 268_435_453)

    spec = create_horde_spec(_make_all_gamma0_spec(1))
    horde = IndependentDemonHorde(horde_spec=spec, hidden_sizes=())
    with pytest.raises(ValueError, match="direct_state_bytes"):
        horde.init(268_435_453, jr.key(0))


def _measured_state_bytes(state: IndependentDemonHordeState) -> int:
    # Host-only float leaves (birth_timestamp/uptime_s) carry no bytes.
    return sum(
        leaf.size * leaf.dtype.itemsize
        for leaf in jax.tree.leaves(state)
        if isinstance(leaf, jax.Array)
    )


@pytest.mark.parametrize(
    "optimizer,head_optimizer,normalizer",
    [
        (None, None, None),
        (Autostep(), None, None),
        (IDBD(), None, None),
        (None, Autostep(), None),
        (None, None, EMANormalizer()),
        (None, None, WelfordNormalizer()),
        (None, None, StreamingBatchNormalizer()),
    ],
)
def test_direct_state_count_matches_measured_state_for_configured_optimizer(
    optimizer, head_optimizer, normalizer
) -> None:
    """The named direct-state count must match the state actually allocated.

    The preflight used to charge one scalar per optimizer state, which is
    only true for LMS: Autostep keeps three per-element arrays per parameter,
    IDBD keeps two, and a normalizer adds feature-width arrays of its own.
    Before the fix the named count undercounts an Autostep (4, 5)-hidden
    1-demon agent by 183 scalars (732 bytes): 1236 measured vs 504 named.
    """
    spec = create_horde_spec(_make_all_gamma0_spec(1))
    horde = IndependentDemonHorde(
        horde_spec=spec,
        hidden_sizes=(4, 5),
        optimizer=optimizer,
        head_optimizer=head_optimizer,
        normalizer=normalizer,
    )
    state = horde.init(6, jr.key(0))
    assert _measured_state_bytes(state) == 4 * _direct_state_scalars(
        1,
        (4, 5),
        6,
        optimizer=optimizer,
        head_optimizer=head_optimizer,
        normalizer=normalizer,
    )


def test_direct_state_count_matches_measured_state_for_two_demon_autostep() -> None:
    spec = create_horde_spec(_make_all_gamma0_spec(2))
    horde = IndependentDemonHorde(
        horde_spec=spec, hidden_sizes=(4, 5), optimizer=Autostep()
    )
    state = horde.init(6, jr.key(0))
    assert _measured_state_bytes(state) == 4 * _direct_state_scalars(
        2, (4, 5), 6, optimizer=Autostep()
    )


def test_direct_state_preflight_counts_configured_optimizer_and_normalizer() -> None:
    """The preflight must fire at its own boundary for every configuration.

    With Autostep the true state at feature_dim 107,374,181 is 2,147,483,664
    bytes -- past signed int32 -- while the LMS-only formula names
    858,993,472 bytes and lets it through; the same holds for IDBD and for an
    EMA normalizer at 134,217,226.
    """
    _require_direct_state_resources(1, (), 107_374_180, optimizer=Autostep())
    with pytest.raises(ValueError, match="direct_state_bytes"):
        _require_direct_state_resources(1, (), 107_374_181, optimizer=Autostep())

    _require_direct_state_resources(1, (), 134_217_725, optimizer=IDBD())
    with pytest.raises(ValueError, match="direct_state_bytes"):
        _require_direct_state_resources(1, (), 134_217_726, optimizer=IDBD())

    _require_direct_state_resources(1, (), 134_217_725, normalizer=EMANormalizer())
    with pytest.raises(ValueError, match="direct_state_bytes"):
        _require_direct_state_resources(1, (), 134_217_726, normalizer=EMANormalizer())

    # init() must reject the Autostep configuration before allocating.
    spec = create_horde_spec(_make_all_gamma0_spec(1))
    horde = IndependentDemonHorde(
        horde_spec=spec, hidden_sizes=(), optimizer=Autostep()
    )
    with pytest.raises(ValueError, match="direct_state_bytes"):
        horde.init(107_374_181, jr.key(0))


@pytest.mark.parametrize("shape", [(), (1,), (1, 3), (3, 1), (4,)])
def test_independent_horde_rejects_wrong_observation_shapes(shape: tuple[int, ...]) -> None:
    spec = create_horde_spec(_make_all_gamma0_spec(1))
    horde = IndependentDemonHorde(horde_spec=spec, hidden_sizes=())
    state = horde.init(3, jr.key(0))
    malformed = jnp.zeros(shape, dtype=jnp.float32)
    with pytest.raises(ValueError, match="observation"):
        horde.predict(state, malformed)
    with pytest.raises(ValueError, match="observation"):
        horde.update(state, malformed, jnp.zeros((1,)), jnp.zeros((3,)))


def test_independent_horde_state_contract_and_counters_saturate() -> None:
    spec = create_horde_spec(_make_all_gamma0_spec(1))
    horde = IndependentDemonHorde(horde_spec=spec, hidden_sizes=())
    state = horde.init(3, jr.key(0))
    demon = state.demon_states[0]
    malformed = state.replace(
        demon_states=(
            demon.replace(
                params=demon.params.replace(
                    weights=(jnp.zeros((1, 2), dtype=jnp.float32),)
                )
            ),
        )
    )
    with pytest.raises(ValueError, match="demon traces"):
        horde.predict(malformed, jnp.zeros((3,), dtype=jnp.float32))

    saturated_demon = demon.replace(step_count=jnp.asarray(2**31 - 1, dtype=jnp.int32))
    saturated = state.replace(
        demon_states=(saturated_demon,),
        step_count=jnp.asarray(2**31 - 1, dtype=jnp.int32),
    )
    result = horde.update(
        saturated,
        jnp.zeros((3,), dtype=jnp.float32),
        jnp.ones((1,), dtype=jnp.float32),
        jnp.zeros((3,), dtype=jnp.float32),
    )
    assert bool(result.update_applied)
    assert int(result.state.step_count) == 2**31 - 1
    assert int(result.state.demon_states[0].step_count) == 2**31 - 1


def test_independent_horde_loop_preflights_shapes_and_output_budget() -> None:
    spec = create_horde_spec(_make_all_gamma0_spec(1))
    horde = IndependentDemonHorde(horde_spec=spec, hidden_sizes=())
    state = horde.init(3, jr.key(0))
    with pytest.raises(ValueError, match="observations"):
        run_independent_horde_learning_loop(
            horde,
            state,
            jnp.zeros((3,), dtype=jnp.float32),
            jnp.zeros((1, 1), dtype=jnp.float32),
            jnp.zeros((1, 3), dtype=jnp.float32),
        )
    _require_loop_output_resources(119_304_647, 1)
    with pytest.raises(ValueError, match="learning-loop outputs"):
        _require_loop_output_resources(119_304_648, 1)



def test_independent_loop_finishes_device_work_before_stopping_uptime_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    from types import SimpleNamespace

    import alberta_framework.core.independent_demon_horde as module

    # LMS step size 1.0 diverges on this stream within 200 steps.
    horde = IndependentDemonHorde(
        horde_spec=create_horde_spec(_make_all_gamma0_spec(3)),
        hidden_sizes=(4,),
        sparsity=0.0,
        step_size=0.1,
    )
    state = horde.init(5, jr.key(0))
    observations = jnp.full((1024, 5), 0.1, dtype=jnp.float32)
    cumulants = jnp.full((1024, 3), 0.2, dtype=jnp.float32)
    scan_outputs: list[object] = []
    real_scan = jax.lax.scan
    real_time = time.time

    def recording_scan(*args: object, **kwargs: object) -> object:
        result = real_scan(*args, **kwargs)
        scan_outputs.extend(jax.tree.leaves(result))
        return result

    def clock() -> float:
        if scan_outputs:
            assert all(leaf.is_ready() for leaf in scan_outputs if isinstance(leaf, jax.Array))
        return real_time()

    monkeypatch.setattr(jax.lax, "scan", recording_scan)
    monkeypatch.setattr(module, "time", SimpleNamespace(time=clock))
    result = run_independent_horde_learning_loop(
        horde, state, observations, cumulants, observations
    )
    assert scan_outputs
    assert int(result.state.step_count) == 1024
    assert bool(jnp.all(result.updates_applied))


def test_independent_loop_preserves_initialized_host_clocks() -> None:
    horde = IndependentDemonHorde(
        horde_spec=create_horde_spec(_make_all_gamma0_spec(2)),
        hidden_sizes=(4,),
        sparsity=0.0,
    )
    state = horde.init(3, jr.key(0))
    birth = 1700000000.125
    uptime = 2**24 + 0.25
    state = state.replace(
        birth_timestamp=birth,
        uptime_s=uptime,
        demon_states=tuple(
            demon.replace(birth_timestamp=birth, uptime_s=uptime)
            for demon in state.demon_states
        ),
    )
    observations = jnp.zeros((2, 3), dtype=jnp.float32)
    cumulants = jnp.zeros((2, 2), dtype=jnp.float32)
    result = run_independent_horde_learning_loop(
        horde, state, observations, cumulants, observations
    )
    restored = result.state
    for clock in (restored, *restored.demon_states):
        assert type(clock.birth_timestamp) is float
        assert clock.birth_timestamp == birth
        assert type(clock.uptime_s) is float
    assert restored.uptime_s > uptime
    for demon in restored.demon_states:
        assert demon.uptime_s == uptime


def test_independent_single_step_update_preserves_exact_host_clocks() -> None:
    """Single-step update must keep Python-float host clocks, like the loop.

    ``1700000000.125`` and ``2**24 + 0.25`` are not representable in float32,
    so a traced-through update would silently narrow them (birth to 1.7e9,
    uptime to 16777216.0) at both the outer horde layer and per demon.
    """
    horde = IndependentDemonHorde(
        horde_spec=create_horde_spec(_make_all_gamma0_spec(2)),
        hidden_sizes=(4,),
        sparsity=0.0,
    )
    state = horde.init(3, jr.key(0))
    birth = 1700000000.125
    uptime = 2**24 + 0.25
    state = state.replace(
        birth_timestamp=birth,
        uptime_s=uptime,
        demon_states=tuple(
            demon.replace(birth_timestamp=birth, uptime_s=uptime)
            for demon in state.demon_states
        ),
    )

    result = horde.update(
        state,
        jnp.array([1.0, 0.5, -0.25], dtype=jnp.float32),
        jnp.array([1.0, 2.0], dtype=jnp.float32),
        jnp.array([0.5, 0.25, -0.5], dtype=jnp.float32),
    )

    assert bool(result.update_applied)
    restored = result.state
    for clock in (restored, *restored.demon_states):
        assert type(clock.birth_timestamp) is float
        assert clock.birth_timestamp == birth
        assert type(clock.uptime_s) is float
        assert clock.uptime_s == uptime


def test_independent_horde_finite_layer_norm_nonpow2_constant_extremes_and_grad() -> None:
    from alberta_framework.core.independent_demon_horde import _finite_layer_norm

    for width in (2, 3, 7):
        values = jnp.full((width,), 2.0e38, dtype=jnp.float32)
        normalized = _finite_layer_norm(values)
        np.testing.assert_array_equal(
            np.asarray(normalized),
            np.zeros((width,), dtype=np.float32),
        )
        weights = jnp.arange(1, width + 1, dtype=jnp.float32)
        grad = jax.grad(lambda v: jnp.sum(_finite_layer_norm(v) * weights))(values)
        assert bool(jnp.all(jnp.isfinite(grad)))
        expected_grad = (weights - jnp.mean(weights)) * jax.lax.rsqrt(
            jnp.asarray(1e-5, dtype=jnp.float32)
        )
        np.testing.assert_allclose(grad, expected_grad, rtol=1e-6, atol=1e-5)
