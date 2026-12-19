"""Tests for the HordeLearner, learning loops, and equivalence with MultiHeadMLPLearner."""

import math

import chex
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from alberta_framework import (
    LMS,
    AGCBounding,
    Autostep,
    BatchedHordeResult,
    DemonType,
    EMANormalizer,
    GVFSpec,
    HordeLearner,
    HordeLearningResult,
    IndependentDemonHorde,
    MultiHeadMLPLearner,
    MultiHeadMLPState,
    ObGDBounding,
    create_horde_spec,
    run_horde_learning_loop,
    run_horde_learning_loop_batched,
    run_multi_head_learning_loop,
)


def _make_all_gamma0_spec(n: int) -> list[GVFSpec]:
    """Helper: create n prediction demons with gamma=0."""
    return [
        GVFSpec(
            name=f"d{i}", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0, cumulant_index=i
        )
        for i in range(n)
    ]


def _shape_contract_horde() -> tuple[HordeLearner, MultiHeadMLPState]:
    horde = HordeLearner(
        horde_spec=create_horde_spec(_make_all_gamma0_spec(3)),
        hidden_sizes=(4,),
        sparsity=0.0,
    )
    return horde, horde.init(5, jr.key(0))


@pytest.mark.parametrize(
    "cumulants",
    [
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.ones((1,), dtype=jnp.float32),
        jnp.ones((3, 1), dtype=jnp.float32),
    ],
)
def test_horde_update_rejects_wrong_cumulant_shape(cumulants: jnp.ndarray) -> None:
    horde, state = _shape_contract_horde()
    with pytest.raises(ValueError, match=r"cumulants must have shape \(3,\)"):
        horde.update(
            state,
            jnp.ones((5,), dtype=jnp.float32),
            cumulants,
            jnp.zeros((5,), dtype=jnp.float32),
        )


@pytest.mark.parametrize(
    ("field", "cumulants", "discounts"),
    [
        (
            "cumulants",
            jnp.ones((1,), dtype=jnp.float32),
            jnp.ones((3,), dtype=jnp.float32),
        ),
        (
            "discounts",
            jnp.ones((3,), dtype=jnp.float32),
            jnp.asarray(0.9, dtype=jnp.float32),
        ),
        (
            "discounts",
            jnp.ones((3,), dtype=jnp.float32),
            jnp.ones((3, 1), dtype=jnp.float32),
        ),
    ],
)
def test_horde_update_with_discounts_rejects_wrong_head_vector_shape(
    field: str,
    cumulants: jnp.ndarray,
    discounts: jnp.ndarray,
) -> None:
    horde, state = _shape_contract_horde()
    with pytest.raises(ValueError, match=rf"{field} must have shape \(3,\)"):
        horde.update_with_discounts(
            state,
            jnp.ones((5,), dtype=jnp.float32),
            cumulants,
            jnp.zeros((5,), dtype=jnp.float32),
            discounts,
        )


# =============================================================================
# Equivalence: all-gamma=0 HordeLearner == MultiHeadMLPLearner
# =============================================================================


class TestHordeEquivalence:
    """All-gamma=0 Horde should produce identical results to MultiHeadMLPLearner."""

    def test_identical_predictions(self):
        """Predictions should match exactly."""
        n_heads = 3
        feature_dim = 5
        spec = create_horde_spec(_make_all_gamma0_spec(n_heads))

        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            step_size=1.0,
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        multi = MultiHeadMLPLearner(
            n_heads=n_heads,
            hidden_sizes=(16,),
            step_size=1.0,
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )

        key = jr.key(42)
        h_state = horde.init(feature_dim, key)
        m_state = multi.init(feature_dim, key)

        obs = jnp.array([1.0, 0.5, -0.3, 0.2, 0.8])

        h_preds = horde.predict(h_state, obs)
        m_preds = multi.predict(m_state, obs)

        chex.assert_trees_all_close(h_preds, m_preds)

    def test_identical_updates(self):
        """Updates with gamma=0 should match MultiHeadMLPLearner exactly."""
        n_heads = 3
        feature_dim = 5
        spec = create_horde_spec(_make_all_gamma0_spec(n_heads))

        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            step_size=1.0,
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        multi = MultiHeadMLPLearner(
            n_heads=n_heads,
            hidden_sizes=(16,),
            step_size=1.0,
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )

        key = jr.key(42)
        h_state = horde.init(feature_dim, key)
        m_state = multi.init(feature_dim, key)

        obs = jnp.array([1.0, 0.5, -0.3, 0.2, 0.8])
        targets = jnp.array([1.0, 2.0, 3.0])
        next_obs = jnp.zeros(feature_dim)  # doesn't matter for gamma=0

        h_result = horde.update(h_state, obs, targets, next_obs)
        m_result = multi.update(m_state, obs, targets)

        chex.assert_trees_all_close(h_result.predictions, m_result.predictions)
        chex.assert_trees_all_close(h_result.td_errors, m_result.errors)
        chex.assert_trees_all_close(h_result.per_demon_metrics, m_result.per_head_metrics)
        chex.assert_trees_all_close(h_result.trunk_bounding_metric, m_result.trunk_bounding_metric)

    def test_multi_step_equivalence(self):
        """Multiple steps should stay equivalent."""
        n_heads = 2
        feature_dim = 5
        num_steps = 20
        spec = create_horde_spec(_make_all_gamma0_spec(n_heads))

        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            step_size=1.0,
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        multi = MultiHeadMLPLearner(
            n_heads=n_heads,
            hidden_sizes=(16,),
            step_size=1.0,
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )

        key = jr.key(42)
        k1, k2, k3 = jr.split(key, 3)

        h_state = horde.init(feature_dim, k1)
        m_state = multi.init(feature_dim, k1)

        observations = jr.normal(k2, (num_steps, feature_dim))
        targets = jr.normal(k3, (num_steps, n_heads))
        next_observations = jnp.zeros((num_steps, feature_dim))

        h_result = run_horde_learning_loop(horde, h_state, observations, targets, next_observations)
        m_result = run_multi_head_learning_loop(multi, m_state, observations, targets)

        chex.assert_trees_all_close(
            h_result.per_demon_metrics, m_result.per_head_metrics, rtol=1e-5
        )


# =============================================================================
# TD target computation
# =============================================================================


class TestHordeTDTargets:
    """Tests for correct TD target computation."""

    def test_gamma0_target_equals_cumulant(self):
        """For gamma=0, TD target should equal the cumulant."""
        spec = create_horde_spec(_make_all_gamma0_spec(2))
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
        )
        state = horde.init(5, jr.key(42))

        obs = jnp.ones(5)
        cumulants = jnp.array([1.0, 2.0])
        next_obs = jnp.ones(5) * 99.0  # should not matter

        result = horde.update(state, obs, cumulants, next_obs)

        chex.assert_trees_all_close(result.td_targets, cumulants)

    def test_temporal_demon_td_target(self):
        """For gamma=0.9, target = cumulant + 0.9 * V(s')."""
        demons = [
            GVFSpec(
                name="temporal",
                demon_type=DemonType.PREDICTION,
                gamma=0.9,
                lamda=0.0,
                cumulant_index=0,
            ),
        ]
        spec = create_horde_spec(demons)
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
        )
        state = horde.init(5, jr.key(42))

        obs = jnp.ones(5)
        cumulant = jnp.array([1.0])
        next_obs = jnp.ones(5) * 0.5

        # Compute expected target manually
        v_next = horde.predict(state, next_obs)
        expected_target = cumulant + 0.9 * v_next

        result = horde.update(state, obs, cumulant, next_obs)

        chex.assert_trees_all_close(result.td_targets, expected_target, atol=1e-6)


# =============================================================================
# Mixed gamma tests
# =============================================================================


class TestHordeMixedGamma:
    """Tests with mixed gamma=0 and gamma>0 demons."""

    def test_mixed_gamma_demons(self):
        """3 gamma=0 + 2 gamma=0.9 demons should work independently."""
        demons = [
            GVFSpec(
                name="d0", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0, cumulant_index=0
            ),
            GVFSpec(
                name="d1", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0, cumulant_index=1
            ),
            GVFSpec(
                name="d2", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0, cumulant_index=2
            ),
            GVFSpec(
                name="d3", demon_type=DemonType.PREDICTION, gamma=0.9, lamda=0.0, cumulant_index=3
            ),
            GVFSpec(
                name="d4", demon_type=DemonType.PREDICTION, gamma=0.9, lamda=0.0, cumulant_index=4
            ),
        ]
        spec = create_horde_spec(demons)
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        state = horde.init(5, jr.key(42))

        obs = jnp.ones(5)
        cumulants = jnp.array([1.0, 2.0, 3.0, 0.5, 0.8])
        next_obs = jnp.ones(5) * 0.5

        result = horde.update(state, obs, cumulants, next_obs)

        # gamma=0 demons: targets == cumulants
        chex.assert_trees_all_close(result.td_targets[:3], cumulants[:3], atol=1e-6)

        # gamma=0.9 demons: targets = cumulant + 0.9 * V(s')
        v_next = horde.predict(state, next_obs)
        expected_d3 = cumulants[3] + 0.9 * v_next[3]
        expected_d4 = cumulants[4] + 0.9 * v_next[4]
        chex.assert_trees_all_close(result.td_targets[3], expected_d3, atol=1e-6)
        chex.assert_trees_all_close(result.td_targets[4], expected_d4, atol=1e-6)

        # All results should be finite
        chex.assert_tree_all_finite(result.predictions)
        chex.assert_tree_all_finite(result.per_demon_metrics)


# =============================================================================
# Trace decay tests
# =============================================================================


class TestHordeTraceDecay:
    """Tests for per-head trace decay with lambda > 0."""

    def test_trace_accumulates_with_lamda(self):
        """Demons with lambda>0 should accumulate traces per-head."""
        demons = [
            GVFSpec(
                name="no_trace",
                demon_type=DemonType.PREDICTION,
                gamma=0.9,
                lamda=0.0,
                cumulant_index=0,
            ),
            GVFSpec(
                name="with_trace",
                demon_type=DemonType.PREDICTION,
                gamma=0.9,
                lamda=0.8,
                cumulant_index=1,
            ),
        ]
        spec = create_horde_spec(demons)
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
        )

        key = jr.key(42)
        state = horde.init(5, key)

        obs1 = jnp.ones(5)
        obs2 = jnp.ones(5) * 0.5
        cumulants = jnp.array([1.0, 1.0])

        # Step 1
        r1 = horde.update(state, obs1, cumulants, obs2)
        # Step 2
        r2 = horde.update(r1.state, obs2, cumulants, obs1)

        # Head 0 (gamma*lambda=0.0): traces should not accumulate
        # Head 1 (gamma*lambda=0.72): traces should accumulate
        # Both should produce finite results
        chex.assert_tree_all_finite(r2.predictions)
        chex.assert_tree_all_finite(r2.td_errors)

        # Head traces should differ because of different decay rates
        h0_w_trace = r2.state.head_traces[0][0]
        h1_w_trace = r2.state.head_traces[1][0]
        assert not jnp.allclose(h0_w_trace, h1_w_trace)

    @pytest.mark.parametrize("learner_cls", [HordeLearner, IndependentDemonHorde])
    @pytest.mark.parametrize("bounded", ["obgd", "agc_clips_nothing"])
    def test_bounder_metric_never_scales_traces(
        self, learner_cls: type[HordeLearner] | type[IndependentDemonHorde], bounded: str
    ) -> None:
        """Bounding rescales the applied step only; traces decay by gamma*lambda.

        ``Bounder.bound`` returns ``(steps, metric)`` where the metric is for
        reporting (ObGD's step scale, AGC's clipped-unit fraction, 0.0 when
        nothing is clipped). Multiplying it into the stored traces attenuated
        ObGD traces and zeroed AGC traces. A linear demon must match the
        textbook ObGD semi-gradient TD(lambda) reference.
        """
        alpha, gamma, lamda, kappa, dim, n_steps = 0.05, 0.9, 0.8, 2.0, 3, 8
        spec = create_horde_spec(
            [
                GVFSpec(
                    name="d",
                    demon_type=DemonType.PREDICTION,
                    gamma=gamma,
                    lamda=lamda,
                    cumulant_index=0,
                )
            ]
        )
        rng = np.random.default_rng(0)
        xs = rng.normal(size=(n_steps + 1, dim)).astype(np.float32)
        cumulants = (3.0 * rng.normal(size=n_steps)).astype(np.float32)
        bounder = ObGDBounding(kappa=kappa) if bounded == "obgd" else AGCBounding(clip_factor=1e6)
        learner = learner_cls(
            spec,
            hidden_sizes=(),
            optimizer=LMS(step_size=alpha),
            bounder=bounder,
            sparsity=0.0,
            use_layer_norm=False,
        )
        state = learner.init(dim, jr.key(0))

        def head(s: object) -> tuple[np.ndarray, float]:
            if isinstance(s, MultiHeadMLPState):
                w, b = s.head_params.weights[0], s.head_params.biases[0]
            else:
                params = s.demon_states[0].params  # type: ignore[attr-defined]
                w, b = params.weights[0], params.biases[0]
            return np.asarray(w, dtype=np.float64).reshape(-1), float(np.asarray(b).reshape(-1)[0])

        w, b = head(state)
        z_w, z_b = np.zeros(dim), 0.0
        min_scale = 1.0
        for t in range(n_steps):
            state = learner.update(
                state, jnp.asarray(xs[t]), jnp.asarray(cumulants[t : t + 1]), jnp.asarray(xs[t + 1])
            ).state
            x, x_next = xs[t].astype(np.float64), xs[t + 1].astype(np.float64)
            delta = cumulants[t] + gamma * (w @ x_next + b) - (w @ x + b)
            z_w, z_b = gamma * lamda * z_w + x, gamma * lamda * z_b + 1.0
            scale = 1.0
            if bounded == "obgd":
                total = alpha * (np.abs(z_w).sum() + abs(z_b))
                scale = 1.0 / max(kappa * max(abs(delta), 1.0) * total, 1.0)
            min_scale = min(min_scale, scale)
            w, b = w + scale * alpha * delta * z_w, b + scale * alpha * delta * z_b

        if bounded == "obgd":
            assert min_scale < 0.9  # the bound was active
        coded_w, coded_b = head(state)
        np.testing.assert_allclose(coded_w, w, rtol=0.0, atol=1e-4)
        np.testing.assert_allclose(coded_b, b, rtol=0.0, atol=1e-4)


# =============================================================================
# NaN masking
# =============================================================================


class TestHordeNaNMasking:
    """Tests for inactive demon handling via NaN cumulants."""

    def test_nan_cumulant_preserves_state(self):
        """NaN cumulant should keep demon state unchanged."""
        spec = create_horde_spec(_make_all_gamma0_spec(3))
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        state = horde.init(5, jr.key(42))

        obs = jnp.ones(5)
        cumulants = jnp.array([1.0, jnp.nan, 3.0])
        next_obs = jnp.zeros(5)

        result = horde.update(state, obs, cumulants, next_obs)

        # Head 1 should be unchanged
        chex.assert_trees_all_close(
            result.state.head_params.weights[1],
            state.head_params.weights[1],
        )
        # Head 1 error should be NaN
        assert jnp.isnan(result.td_errors[1])

        # Active heads should have changed
        assert not jnp.allclose(
            result.state.head_params.weights[0],
            state.head_params.weights[0],
        )


# =============================================================================
# Config serialization
# =============================================================================


class TestHordeConfig:
    """Tests for HordeLearner config serialization."""

    def test_config_roundtrip(self):
        """to_config/from_config should preserve all settings."""
        demons = [
            GVFSpec(
                name="d0", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0, cumulant_index=0
            ),
            GVFSpec(
                name="d1", demon_type=DemonType.PREDICTION, gamma=0.9, lamda=0.8, cumulant_index=1
            ),
        ]
        spec = create_horde_spec(demons)
        original = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(32, 16),
            step_size=0.5,
            sparsity=0.8,
            leaky_relu_slope=0.02,
            use_layer_norm=False,
            bounder=ObGDBounding(kappa=3.0),
        )

        config = original.to_config()
        assert config["type"] == "HordeLearner"
        assert len(config["horde_spec"]["demons"]) == 2

        restored = HordeLearner.from_config(config)

        # Verify reconstruction
        assert restored.n_demons == 2
        assert restored.horde_spec.demons[0].name == "d0"
        assert restored.horde_spec.demons[1].gamma == 0.9
        assert restored.horde_spec.demons[1].lamda == 0.8

        # Verify produces same predictions
        key = jr.key(42)
        obs = jnp.ones(5)

        s1 = original.init(5, key)
        s2 = restored.init(5, key)

        p1 = original.predict(s1, obs)
        p2 = restored.predict(s2, obs)

        chex.assert_trees_all_close(p1, p2)

    def test_config_roundtrip_with_head_optimizer(self):
        """Config should handle head_optimizer."""
        demons = [
            GVFSpec(
                name="d0", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0, cumulant_index=0
            )
        ]
        spec = create_horde_spec(demons)
        original = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            head_optimizer=Autostep(initial_step_size=0.01),
        )

        config = original.to_config()
        restored = HordeLearner.from_config(config)

        key = jr.key(42)
        s1 = original.init(5, key)
        s2 = restored.init(5, key)

        chex.assert_trees_all_close(
            original.predict(s1, jnp.ones(5)),
            restored.predict(s2, jnp.ones(5)),
        )


# =============================================================================
# Linear baseline
# =============================================================================


class TestHordeLinearBaseline:
    """Tests for HordeLearner with hidden_sizes=() (linear baseline)."""

    def test_linear_with_temporal_demons(self):
        """hidden_sizes=() should work with gamma>0 demons."""
        demons = [
            GVFSpec(
                name="d0", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0, cumulant_index=0
            ),
            GVFSpec(
                name="d1", demon_type=DemonType.PREDICTION, gamma=0.9, lamda=0.5, cumulant_index=1
            ),
        ]
        spec = create_horde_spec(demons)
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        state = horde.init(5, jr.key(42))

        obs = jnp.ones(5)
        cumulants = jnp.array([1.0, 0.5])
        next_obs = jnp.ones(5) * 0.5

        result = horde.update(state, obs, cumulants, next_obs)

        chex.assert_shape(result.predictions, (2,))
        chex.assert_tree_all_finite(result.predictions)
        chex.assert_tree_all_finite(result.per_demon_metrics)


# =============================================================================
# Scan loop tests
# =============================================================================


class TestRunHordeLearningLoop:
    """Tests for run_horde_learning_loop."""

    def test_correct_shapes(self):
        """Scan loop should return correct shapes."""
        n_demons = 3
        num_steps = 50
        feature_dim = 5

        spec = create_horde_spec(_make_all_gamma0_spec(n_demons))
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        state = horde.init(feature_dim, jr.key(0))

        key = jr.key(42)
        k1, k2 = jr.split(key)
        observations = jr.normal(k1, (num_steps, feature_dim))
        cumulants = jr.normal(k2, (num_steps, n_demons))
        next_observations = jnp.zeros((num_steps, feature_dim))

        result = run_horde_learning_loop(horde, state, observations, cumulants, next_observations)

        assert isinstance(result, HordeLearningResult)
        chex.assert_shape(result.per_demon_metrics, (num_steps, n_demons, 3))
        chex.assert_shape(result.td_errors, (num_steps, n_demons))

    def test_preserves_initialized_host_clocks(self) -> None:
        """The scan boundary should not narrow host-only lifecycle metadata."""
        horde, state = _shape_contract_horde()
        birth_timestamp = 1_700_000_000.125
        uptime_s = float(2**24) + 0.25
        state = state.replace(
            birth_timestamp=birth_timestamp,
            uptime_s=uptime_s,
        )
        observations = jnp.ones((2, 5), dtype=jnp.float32)
        cumulants = jnp.zeros((2, 3), dtype=jnp.float32)

        result = run_horde_learning_loop(
            horde,
            state,
            observations,
            cumulants,
            observations,
        )

        assert isinstance(result.state.birth_timestamp, float)
        assert result.state.birth_timestamp == birth_timestamp
        assert isinstance(result.state.uptime_s, float)
        assert result.state.uptime_s > uptime_s

    def test_deterministic(self):
        """Same inputs should give identical results."""
        spec = create_horde_spec(_make_all_gamma0_spec(2))
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        state = horde.init(5, jr.key(0))

        key = jr.key(42)
        k1, k2 = jr.split(key)
        obs = jr.normal(k1, (30, 5))
        cums = jr.normal(k2, (30, 2))
        next_obs = jnp.zeros((30, 5))

        r1 = run_horde_learning_loop(horde, state, obs, cums, next_obs)
        r2 = run_horde_learning_loop(horde, state, obs, cums, next_obs)

        chex.assert_trees_all_close(r1.per_demon_metrics, r2.per_demon_metrics)
        chex.assert_trees_all_close(r1.td_errors, r2.td_errors)

    def test_with_normalizer(self):
        """Should work with EMANormalizer."""
        spec = create_horde_spec(_make_all_gamma0_spec(2))
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
            normalizer=EMANormalizer(),
            bounder=ObGDBounding(kappa=2.0),
        )
        state = horde.init(5, jr.key(0))

        key = jr.key(42)
        k1, k2 = jr.split(key)
        obs = jr.normal(k1, (30, 5))
        cums = jr.normal(k2, (30, 2))
        next_obs = jnp.zeros((30, 5))

        result = run_horde_learning_loop(horde, state, obs, cums, next_obs)
        chex.assert_shape(result.per_demon_metrics, (30, 2, 3))

    def test_temporal_scan_loop(self):
        """Scan loop with gamma>0 demons should work."""
        demons = [
            GVFSpec(
                name="d0", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0, cumulant_index=0
            ),
            GVFSpec(
                name="d1", demon_type=DemonType.PREDICTION, gamma=0.9, lamda=0.0, cumulant_index=1
            ),
        ]
        spec = create_horde_spec(demons)
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        state = horde.init(5, jr.key(0))

        key = jr.key(42)
        k1, k2 = jr.split(key)
        obs = jr.normal(k1, (30, 5))
        cums = jr.normal(k2, (30, 2))
        # next_obs = obs shifted by 1 (realistic TD setting)
        next_obs = jnp.concatenate([obs[1:], obs[:1]], axis=0)

        result = run_horde_learning_loop(horde, state, obs, cums, next_obs)

        chex.assert_shape(result.per_demon_metrics, (30, 2, 3))
        chex.assert_shape(result.td_errors, (30, 2))
        # TD targets for d1 should differ from cumulants
        # (because gamma=0.9 adds V(s') bootstrap)


# =============================================================================
# Batched loop tests
# =============================================================================


class TestRunHordeLearningLoopBatched:
    """Tests for run_horde_learning_loop_batched."""

    def test_correct_shapes(self):
        """Batched loop should return correctly shaped results."""
        n_demons = 3
        num_steps = 30
        feature_dim = 5
        n_seeds = 4

        spec = create_horde_spec(_make_all_gamma0_spec(n_demons))
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )

        key = jr.key(42)
        k1, k2, k3 = jr.split(key, 3)
        obs = jr.normal(k1, (num_steps, feature_dim))
        cums = jr.normal(k2, (num_steps, n_demons))
        next_obs = jnp.zeros((num_steps, feature_dim))
        keys = jr.split(k3, n_seeds)

        result = run_horde_learning_loop_batched(horde, obs, cums, next_obs, keys)

        assert isinstance(result, BatchedHordeResult)
        chex.assert_shape(result.per_demon_metrics, (n_seeds, num_steps, n_demons, 3))
        chex.assert_shape(result.td_errors, (n_seeds, num_steps, n_demons))

    def test_different_seeds_different_results(self):
        """Different seeds should produce different metrics."""
        spec = create_horde_spec(_make_all_gamma0_spec(2))
        horde = HordeLearner(
            horde_spec=spec,
            hidden_sizes=(16,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )

        key = jr.key(42)
        k1, k2, k3 = jr.split(key, 3)
        obs = jr.normal(k1, (30, 5))
        cums = jr.normal(k2, (30, 2))
        next_obs = jnp.zeros((30, 5))
        keys = jr.split(k3, 3)

        result = run_horde_learning_loop_batched(horde, obs, cums, next_obs, keys)

        assert not jnp.allclose(result.per_demon_metrics[0], result.per_demon_metrics[1])


# =============================================================================
# Non-stationary config change (chaos test)
# =============================================================================


class TestHordeConfigReload:
    """Test that changing demon gamma/lambda mid-stream via config is safe."""

    def test_gamma_change_mid_stream(self):
        """Changing gamma via new HordeLearner should not cause NaNs."""
        feature_dim = 5

        # Phase 1: all gamma=0
        demons_v1 = _make_all_gamma0_spec(3)
        spec_v1 = create_horde_spec(demons_v1)
        horde_v1 = HordeLearner(
            horde_spec=spec_v1,
            hidden_sizes=(16,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )

        key = jr.key(42)
        k1, k2 = jr.split(key)
        state = horde_v1.init(feature_dim, k1)

        obs = jr.normal(k2, (5,))
        cums = jnp.array([1.0, 2.0, 3.0])
        next_obs = jnp.zeros(feature_dim)

        # Run a few steps
        for _ in range(5):
            result = horde_v1.update(state, obs, cums, next_obs)
            state = result.state

        chex.assert_tree_all_finite(result.predictions)

        # Phase 2: change demon 1 to gamma=0.9
        demons_v2 = [
            GVFSpec(
                name="d0", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0, cumulant_index=0
            ),
            GVFSpec(
                name="d1", demon_type=DemonType.PREDICTION, gamma=0.9, lamda=0.5, cumulant_index=1
            ),
            GVFSpec(
                name="d2", demon_type=DemonType.PREDICTION, gamma=0.0, lamda=0.0, cumulant_index=2
            ),
        ]
        spec_v2 = create_horde_spec(demons_v2)
        horde_v2 = HordeLearner(
            horde_spec=spec_v2,
            hidden_sizes=(16,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )

        # Continue from existing state with new horde
        for _ in range(5):
            result = horde_v2.update(state, obs, cums, next_obs)
            state = result.state

        # Should not produce NaNs
        chex.assert_tree_all_finite(result.predictions)
        chex.assert_tree_all_finite(result.td_errors)
        chex.assert_tree_all_finite(result.per_demon_metrics)


# =============================================================================
# Per-head gamma_lamda on MultiHeadMLPLearner
# =============================================================================


class TestPerHeadGammaLamda:
    """Tests for per_head_gamma_lamda parameter on MultiHeadMLPLearner."""

    def test_none_preserves_existing_behavior(self):
        """per_head_gamma_lamda=None should match default behavior."""
        key = jr.key(42)
        k1, k2, k3 = jr.split(key, 3)
        observations = jr.normal(k2, (20, 5))
        targets = jr.normal(k3, (20, 2))

        learner_default = MultiHeadMLPLearner(
            n_heads=2,
            hidden_sizes=(),
            sparsity=0.0,
            gamma=0.5,
            lamda=0.3,
            bounder=ObGDBounding(kappa=2.0),
        )
        learner_explicit = MultiHeadMLPLearner(
            n_heads=2,
            hidden_sizes=(),
            sparsity=0.0,
            gamma=0.5,
            lamda=0.3,
            bounder=ObGDBounding(kappa=2.0),
            per_head_gamma_lamda=None,
        )

        s1 = learner_default.init(5, k1)
        s2 = learner_explicit.init(5, k1)

        r1 = run_multi_head_learning_loop(learner_default, s1, observations, targets)
        r2 = run_multi_head_learning_loop(learner_explicit, s2, observations, targets)

        chex.assert_trees_all_close(r1.per_head_metrics, r2.per_head_metrics)

    def test_per_head_decay_differs(self):
        """Different per-head gamma_lamda should produce different traces."""
        learner = MultiHeadMLPLearner(
            n_heads=2,
            hidden_sizes=(16,),
            sparsity=0.0,
            per_head_gamma_lamda=(0.0, 0.72),
            bounder=ObGDBounding(kappa=2.0),
        )
        state = learner.init(5, jr.key(42))

        obs = jnp.ones(5)
        targets = jnp.array([1.0, 1.0])

        # Two steps to let traces accumulate
        r1 = learner.update(state, obs, targets)
        r2 = learner.update(r1.state, obs, targets)

        # Head 0 (gl=0.0): trace should not accumulate
        # Head 1 (gl=0.72): trace should accumulate
        h0_trace = r2.state.head_traces[0][0]
        h1_trace = r2.state.head_traces[1][0]
        assert not jnp.allclose(h0_trace, h1_trace)

    def test_config_roundtrip(self):
        """per_head_gamma_lamda should survive config roundtrip."""
        learner = MultiHeadMLPLearner(
            n_heads=3,
            hidden_sizes=(16,),
            sparsity=0.0,
            per_head_gamma_lamda=(0.0, 0.5, 0.9),
        )
        config = learner.to_config()
        assert config["per_head_gamma_lamda"] == [0.0, 0.5, 0.9]

        restored = MultiHeadMLPLearner.from_config(config)
        restored_config = restored.to_config()
        assert restored_config["per_head_gamma_lamda"] == [0.0, 0.5, 0.9]


def test_gamma_zero_inf_next_pred_is_not_nan_target() -> None:
    """gamma=0 * inf V(s') is 0*inf = NaN and inactivates a prediction demon.

    Fail-closed: a zero discount does not multiply V(s'). The target is the
    cumulant, matching the finite-path algebra.
    """
    spec = create_horde_spec(
        [
            GVFSpec(
                name="p",
                demon_type=DemonType.PREDICTION,
                gamma=0.0,
                lamda=0.0,
                cumulant_index=0,
            ),
            GVFSpec(
                name="v",
                demon_type=DemonType.PREDICTION,
                gamma=0.9,
                lamda=0.0,
                cumulant_index=1,
            ),
        ]
    )
    horde = HordeLearner(
        horde_spec=spec,
        hidden_sizes=(),
        step_size=0.1,
        sparsity=0.0,
        bounder=ObGDBounding(kappa=2.0),
    )
    state = horde.init(2, jr.key(0))
    result = horde.update(
        state,
        jnp.zeros(2, dtype=jnp.float32),
        jnp.array([1.25, 0.5], dtype=jnp.float32),
        jnp.array([jnp.inf, 0.0], dtype=jnp.float32),
    )
    assert bool(jnp.isfinite(result.td_targets[0]))
    chex.assert_trees_all_close(result.td_targets[0], jnp.float32(1.25))
    discounted = horde.update_with_discounts(
        state,
        jnp.zeros(2, dtype=jnp.float32),
        jnp.array([1.25, 0.5], dtype=jnp.float32),
        jnp.array([jnp.inf, 0.0], dtype=jnp.float32),
        jnp.array([0.0, 0.9], dtype=jnp.float32),
    )
    assert bool(jnp.isfinite(discounted.td_targets[0]))
    chex.assert_trees_all_close(discounted.td_targets[0], jnp.float32(1.25))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("step_size", True),
        ("step_size", False),
        ("step_size", float("nan")),
        ("step_size", float("inf")),
        ("step_size", -0.1),
        ("sparsity", True),
        ("sparsity", 1.5),
        ("leaky_relu_slope", True),
        ("leaky_relu_slope", -0.01),
        ("use_layer_norm", 1),
        ("use_layer_norm", 0),
        ("use_layer_norm", np.bool_(True)),
    ],
)
def test_horde_learner_rejects_bool_and_nonfinite_constructor_identities(
    field: str, value: object
) -> None:
    spec = create_horde_spec(_make_all_gamma0_spec(1))
    with pytest.raises(ValueError, match=field):
        HordeLearner(horde_spec=spec, hidden_sizes=(4,), **{field: value})  # type: ignore[arg-type]


def test_horde_learner_keeps_legal_constructor_scalars() -> None:
    spec = create_horde_spec(_make_all_gamma0_spec(1))
    horde = HordeLearner(
        horde_spec=spec,
        hidden_sizes=(4,),
        step_size=np.float64(0.0),
        sparsity=0,
        leaky_relu_slope=np.float32(0.01),
        use_layer_norm=False,
    )
    assert horde._step_size == 0.0
    assert horde._sparsity == 0.0
    assert math.isfinite(horde._leaky_relu_slope)
    assert horde._use_layer_norm is False


def test_mixed_horde_rejects_bool_step_size_before_inner_construction() -> None:
    from alberta_framework.core.horde import MixedHorde

    spec = create_horde_spec(
        [
            GVFSpec(
                name="d0",
                demon_type=DemonType.PREDICTION,
                gamma=0.9,
                lamda=0.8,
                cumulant_index=0,
            )
        ]
    )
    with pytest.raises(ValueError, match="step_size"):
        MixedHorde(horde_spec=spec, hidden_sizes=(4,), step_size=True)  # type: ignore[arg-type]


def test_horde_loop_finishes_device_work_before_stopping_uptime_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    from types import SimpleNamespace

    import jax

    import alberta_framework.core.horde as module

    # LMS step size 1.0 diverges on this stream within 100 steps.
    horde = HordeLearner(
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
    result = run_horde_learning_loop(horde, state, observations, cumulants, observations)
    assert scan_outputs
    assert int(result.state.step_count) == 1024
    assert bool(jnp.all(result.updates_applied))


@pytest.mark.parametrize("obs_value", [0.25, float("nan")], ids=["accepted", "rejected"])
def test_horde_update_and_update_with_discounts_preserve_host_clocks(
    obs_value: float,
) -> None:
    """Single-step Horde updates must retain Python-float lifecycle clocks."""
    horde, state = _shape_contract_horde()
    birth_timestamp = 1_700_000_000.125
    uptime_s = float(2**24) + 0.25
    state = state.replace(
        birth_timestamp=birth_timestamp,
        uptime_s=uptime_s,
    )
    obs = jnp.full((5,), obs_value, dtype=jnp.float32)
    expected_applied = bool(jnp.all(jnp.isfinite(obs)))
    cumulants = jnp.array([1.0, 0.5, -0.25], dtype=jnp.float32)
    next_obs = jnp.zeros((5,), dtype=jnp.float32)
    discounts = jnp.array([0.0, 0.9, 0.5], dtype=jnp.float32)

    direct = horde.update(state, obs, cumulants, next_obs)
    assert bool(direct.update_applied) is expected_applied
    assert type(direct.state.birth_timestamp) is float
    assert type(direct.state.uptime_s) is float
    assert direct.state.birth_timestamp == birth_timestamp
    assert direct.state.uptime_s == uptime_s

    discounted = horde.update_with_discounts(
        state, obs, cumulants, next_obs, discounts
    )
    assert bool(discounted.update_applied) is expected_applied
    assert type(discounted.state.birth_timestamp) is float
    assert type(discounted.state.uptime_s) is float
    assert discounted.state.birth_timestamp == birth_timestamp
    assert discounted.state.uptime_s == uptime_s


def test_horde_update_and_update_with_discounts_traced_under_jit_and_vmap() -> None:
    """HordeLearner update wrappers must trace cleanly under outer jit and vmap."""
    import jax

    horde, state = _shape_contract_horde()
    state = state.replace(
        birth_timestamp=1_700_000_000.125,
        uptime_s=float(2**24) + 0.25,
    )
    cumulants = jnp.array([1.0, 0.5, -0.25], dtype=jnp.float32)
    next_obs = jnp.zeros((5,), dtype=jnp.float32)
    discounts = jnp.array([0.0, 0.9, 0.5], dtype=jnp.float32)

    jitted_direct = jax.jit(horde.update)(
        state, jnp.full((5,), 0.25, dtype=jnp.float32), cumulants, next_obs
    )
    assert bool(jitted_direct.update_applied)
    assert int(jitted_direct.state.step_count) == 1

    jitted_disc = jax.jit(horde.update_with_discounts)(
        state, jnp.full((5,), jnp.nan, dtype=jnp.float32), cumulants, next_obs, discounts
    )
    assert not bool(jitted_disc.update_applied)
    assert int(jitted_disc.state.step_count) == 0

    batch_obs = jnp.stack(
        [jnp.full((5,), 0.25, dtype=jnp.float32), jnp.full((5,), jnp.nan, dtype=jnp.float32)]
    )
    batched = jax.vmap(
        horde.update_with_discounts, in_axes=(None, 0, None, None, None)
    )(state, batch_obs, cumulants, next_obs, discounts)
    chex.assert_trees_all_equal(
        batched.update_applied, jnp.array([True, False], dtype=jnp.bool_)
    )
    chex.assert_trees_all_equal(
        batched.state.step_count, jnp.array([1, 0], dtype=jnp.int32)
    )


def test_horde_final_state_and_batched_loops_finish_device_work_before_stopping_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Final-state and batched Horde loops must synchronize before timing."""
    import time
    from types import SimpleNamespace

    import jax

    import alberta_framework.core.horde as module
    from alberta_framework.core.horde import run_horde_learning_loop_final_state

    horde = HordeLearner(
        horde_spec=create_horde_spec(_make_all_gamma0_spec(2)),
        hidden_sizes=(4,),
        sparsity=0.0,
        step_size=0.1,
    )
    state = horde.init(5, jr.key(0))
    observations = jnp.full((64, 5), 0.1, dtype=jnp.float32)
    cumulants = jnp.full((64, 2), 0.2, dtype=jnp.float32)
    tracked_outputs: list[object] = []
    real_scan = jax.lax.scan
    real_vmap = jax.vmap
    real_time = time.time

    def recording_scan(*args: object, **kwargs: object) -> object:
        result = real_scan(*args, **kwargs)
        tracked_outputs.extend(jax.tree.leaves(result))
        return result

    def recording_vmap(fun: object, *args: object, **kwargs: object) -> object:
        mapped = real_vmap(fun, *args, **kwargs)

        def wrapped(*call_args: object, **call_kwargs: object) -> object:
            result = mapped(*call_args, **call_kwargs)
            tracked_outputs.extend(jax.tree.leaves(result))
            return result

        return wrapped

    def clock() -> float:
        if tracked_outputs:
            assert all(
                leaf.is_ready()
                for leaf in tracked_outputs
                if isinstance(leaf, jax.Array)
                and not isinstance(leaf, jax.core.Tracer)
            )
        return real_time()

    monkeypatch.setattr(jax.lax, "scan", recording_scan)
    monkeypatch.setattr(jax, "vmap", recording_vmap)
    monkeypatch.setattr(module, "time", SimpleNamespace(time=clock))

    final_state = run_horde_learning_loop_final_state(
        horde, state, observations, cumulants, observations
    )
    assert any(
        isinstance(leaf, jax.Array) and not isinstance(leaf, jax.core.Tracer)
        for leaf in tracked_outputs
    )
    assert int(final_state.step_count) == 64

    tracked_outputs.clear()
    batched = run_horde_learning_loop_batched(
        horde, observations, cumulants, observations, jr.split(jr.key(1), 2)
    )
    assert any(
        isinstance(leaf, jax.Array) and not isinstance(leaf, jax.core.Tracer)
        for leaf in tracked_outputs
    )
    assert batched.per_demon_metrics.shape == (2, 64, 2, 3)


def _overflow_target_horde() -> tuple[HordeLearner, MultiHeadMLPState]:
    spec = create_horde_spec(
        [
            GVFSpec(
                name="wide",
                demon_type=DemonType.PREDICTION,
                gamma=0.5,
                lamda=0.0,
                cumulant_index=0,
                terminal_reward=-3.4e38,
            )
        ]
    )
    horde = HordeLearner(
        horde_spec=spec,
        hidden_sizes=(),
        step_size=2.0e-38,
        sparsity=0.0,
    )
    state = horde.init(1, jr.key(0))
    state = state.replace(
        head_params=state.head_params.replace(
            weights=(jnp.array([[1.7e38]], dtype=jnp.float32),)
        )
    )
    return horde, state


def test_horde_recovers_finite_target_when_partial_sum_overflows() -> None:
    """``3e38 + 1.7e38 - 1.7e38`` is a representable target, not a rejection.

    The left-to-right float32 sum overflows at the first addition even
    though every term is finite and the exact GVF target is ``3e38``.
    The demon must stay active and commit its (finite) LMS step.
    """
    horde, state = _overflow_target_horde()
    result = horde.update(
        state,
        jnp.array([0.0], dtype=jnp.float32),
        jnp.array([3.0e38], dtype=jnp.float32),
        jnp.array([2.0], dtype=jnp.float32),
    )
    assert bool(result.update_applied)
    assert bool(result.head_updates_applied[0])
    assert float(result.td_targets[0]) == pytest.approx(3.0e38, rel=1e-6)
    # Bias trace is 1, so the LMS bias step is 3e38 * 2e-38 = 6.
    assert float(result.state.head_params.biases[0][0]) == pytest.approx(
        6.0, rel=1e-5
    )

    discounted = horde.update_with_discounts(
        state,
        jnp.array([0.0], dtype=jnp.float32),
        jnp.array([3.0e38], dtype=jnp.float32),
        jnp.array([2.0], dtype=jnp.float32),
        jnp.array([0.5], dtype=jnp.float32),
    )
    assert bool(discounted.update_applied)
    assert float(discounted.td_targets[0]) == pytest.approx(3.0e38, rel=1e-6)


def test_horde_still_rejects_genuinely_unrepresentable_target() -> None:
    """Control: a target outside float32 stays rejected, state unchanged."""
    spec = create_horde_spec(
        [
            GVFSpec(
                name="wide",
                demon_type=DemonType.PREDICTION,
                gamma=1.0,
                lamda=0.0,
                cumulant_index=0,
            )
        ]
    )
    horde = HordeLearner(
        horde_spec=spec,
        hidden_sizes=(),
        step_size=2.0e-38,
        sparsity=0.0,
    )
    state = horde.init(1, jr.key(0))
    state = state.replace(
        head_params=state.head_params.replace(
            weights=(jnp.array([[1.5e38]], dtype=jnp.float32),)
        )
    )
    result = horde.update(
        state,
        jnp.array([0.0], dtype=jnp.float32),
        jnp.array([3.0e38], dtype=jnp.float32),
        jnp.array([2.0], dtype=jnp.float32),
    )
    # Exact target 3e38 + 3e38 = 6e38 is outside float32.
    assert not bool(result.update_applied)
    assert not bool(result.head_updates_applied[0])
    chex.assert_trees_all_close(result.state.head_params.weights, state.head_params.weights)
    chex.assert_trees_all_close(result.state.head_params.biases, state.head_params.biases)
