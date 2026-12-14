"""Tests for online feature normalization."""

import numbers

import chex
import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework import (
    EMANormalizer,
    EMANormalizerState,
    Normalizer,
    StreamingBatchNormalizer,
    StreamingBatchNormalizerState,
    WelfordNormalizer,
    WelfordNormalizerState,
    normalizer_from_config,
    normalizer_state_nbytes_formula,
)


@pytest.mark.parametrize(
    ("normalizer", "missing_field"),
    [
        (EMANormalizer(epsilon=1e-6, decay=0.75), "epsilon"),
        (EMANormalizer(epsilon=1e-6, decay=0.75), "decay"),
        (WelfordNormalizer(epsilon=1e-6), "epsilon"),
        (StreamingBatchNormalizer(epsilon=1e-4, momentum=0.75), "epsilon"),
        (StreamingBatchNormalizer(epsilon=1e-4, momentum=0.75), "momentum"),
    ],
)
def test_from_config_rejects_missing_constructor_parameters(
    normalizer: EMANormalizer | WelfordNormalizer | StreamingBatchNormalizer,
    missing_field: str,
) -> None:
    """A truncated saved config must not silently adopt constructor defaults."""
    config = normalizer.to_config()
    del config[missing_field]

    with pytest.raises(ValueError, match="missing required fields"):
        normalizer_from_config(config)


class TestEMANormalizer:
    """Tests for the EMANormalizer class."""

    def test_init_creates_correct_state(self, feature_dim):
        """EMANormalizer init should create state with zero mean, unit variance."""
        normalizer = EMANormalizer()
        state = normalizer.init(feature_dim)

        assert isinstance(state, EMANormalizerState)
        chex.assert_shape(state.mean, (feature_dim,))
        chex.assert_shape(state.var, (feature_dim,))
        chex.assert_trees_all_close(state.mean, jnp.zeros(feature_dim))
        chex.assert_trees_all_close(state.var, jnp.ones(feature_dim))
        assert state.sample_count == 0.0

    def test_normalize_updates_statistics(self, sample_observation):
        """Normalizing should update mean and variance estimates."""
        normalizer = EMANormalizer()
        state = normalizer.init(len(sample_observation))

        normalized, new_state = normalizer.normalize(state, sample_observation)

        # Count should increase
        assert new_state.sample_count == 1.0

        # Mean should have moved toward the observation
        with pytest.raises(AssertionError):
            chex.assert_trees_all_close(new_state.mean, state.mean)

    def test_normalize_returns_finite_values(self, sample_observation):
        """Normalized output should always be finite."""
        normalizer = EMANormalizer()
        state = normalizer.init(len(sample_observation))

        normalized, _ = normalizer.normalize(state, sample_observation)

        chex.assert_tree_all_finite(normalized)

    def test_normalize_only_does_not_update_state(self, sample_observation):
        """normalize_only should not modify the state."""
        normalizer = EMANormalizer()
        state = normalizer.init(len(sample_observation))

        # First update state
        _, state = normalizer.normalize(state, sample_observation)
        original_count = state.sample_count

        # normalize_only should not change count
        _ = normalizer.normalize_only(state, sample_observation)

        assert state.sample_count == original_count

    def test_update_only_does_not_return_normalized(self, sample_observation):
        """update_only should only update state, returning new state."""
        normalizer = EMANormalizer()
        state = normalizer.init(len(sample_observation))

        new_state = normalizer.update_only(state, sample_observation)

        assert isinstance(new_state, EMANormalizerState)
        assert new_state.sample_count == 1.0

    def test_repeated_updates_converge(self, sample_observation):
        """Mean and variance should converge with repeated identical inputs."""
        normalizer = EMANormalizer(decay=0.9)
        state = normalizer.init(len(sample_observation))

        # Repeatedly normalize the same observation
        for _ in range(32):
            _, state = normalizer.normalize(state, sample_observation)

        # Mean should be close to the observation
        # (not exact due to decay and numerical issues)
        chex.assert_trees_all_close(state.mean, sample_observation, atol=0.5)

    @pytest.mark.parametrize("decay", [0.9, 1.0])
    def test_warmup_uses_initial_moment_pseudo_sample(self, decay: float) -> None:
        """Warmup treats the initialized moments as one explicit pseudo-sample."""
        normalizer = EMANormalizer(decay=decay)
        state = normalizer.init(1)

        _, state = normalizer.normalize(
            state,
            jnp.asarray([5.0], dtype=jnp.float32),
        )
        chex.assert_trees_all_equal(state.mean, jnp.asarray([2.5], dtype=jnp.float32))
        chex.assert_trees_all_equal(state.var, jnp.asarray([6.75], dtype=jnp.float32))

        _, state = normalizer.normalize(
            state,
            jnp.asarray([7.0], dtype=jnp.float32),
        )
        chex.assert_trees_all_equal(state.mean, jnp.asarray([4.0], dtype=jnp.float32))
        chex.assert_trees_all_close(
            state.var,
            jnp.asarray([9.0], dtype=jnp.float32),
            atol=1e-6,
            rtol=0.0,
        )

    @pytest.mark.parametrize(
        ("decay", "expected_mean"),
        [(0.0, 5.0), (0.1, 4.5), (0.49, 2.55)],
    )
    def test_warmup_respects_decay_below_one_half(
        self,
        decay: float,
        expected_mean: float,
    ) -> None:
        """The first effective decay is the smaller of the target and one half."""
        normalizer = EMANormalizer(decay=decay)
        state = normalizer.init(1)

        _, state = normalizer.normalize(
            state,
            jnp.asarray([5.0], dtype=jnp.float32),
        )

        chex.assert_trees_all_close(
            state.mean,
            jnp.asarray([expected_mean], dtype=jnp.float32),
            atol=1e-6,
            rtol=0.0,
        )

    @pytest.mark.parametrize(
        ("decay", "expected"),
        [
            (0.9, "ema-zero-mean-unit-variance-prior-bounded-recency"),
            (
                1.0,
                "ema-zero-mean-unit-variance-prior-"
                "cumulative-float32-fail-stop-at-2p24",
            ),
        ],
    )
    def test_config_names_prior_regularized_semantics(
        self,
        decay: float,
        expected: str,
    ) -> None:
        """Serialized semantics distinguish EMA's prior from other estimators."""
        assert EMANormalizer(decay=decay).to_config()["estimator_semantics"] == expected

    @pytest.mark.parametrize(
        ("decay", "legacy"),
        [
            (0.9, "bounded-recency"),
            (1.0, "cumulative-float32-fail-stop-at-2p24"),
        ],
    )
    def test_legacy_generic_semantics_load_and_canonicalize(
        self,
        decay: float,
        legacy: str,
    ) -> None:
        """Existing receipts still load, then serialize the explicit contract."""
        config = EMANormalizer(decay=decay).to_config()
        config["estimator_semantics"] = legacy

        restored = normalizer_from_config(config)

        assert isinstance(restored, EMANormalizer)
        assert restored.to_config()["estimator_semantics"].startswith(
            "ema-zero-mean-unit-variance-prior-"
        )

    def test_generic_semantics_alias_must_match_decay_family(self) -> None:
        """A legacy alias cannot disguise a bounded/cumulative mismatch."""
        config = EMANormalizer(decay=1.0).to_config()
        config["estimator_semantics"] = "bounded-recency"
        with pytest.raises(ValueError, match="estimator_semantics"):
            normalizer_from_config(config)

    @pytest.mark.parametrize("invalid", [[], {}])
    def test_estimator_semantics_requires_a_string(self, invalid: object) -> None:
        """Malformed JSON values fail with the loader's stable config error."""
        config = EMANormalizer(decay=0.9).to_config()
        config["estimator_semantics"] = invalid

        with pytest.raises(ValueError, match="estimator_semantics"):
            normalizer_from_config(config)

    def test_zero_decay_recovers_from_nonfinite_unused_moments(self) -> None:
        """A zero-decay update does not consume either previous moment."""
        normalizer = EMANormalizer(decay=0.0)
        obs = jnp.array([1.0, -2.0], dtype=jnp.float32)
        state = normalizer.normalize(normalizer.init(2), obs)[1]
        state = state.replace(
            mean=jnp.full(2, jnp.inf, dtype=jnp.float32),
            var=jnp.full(2, jnp.inf, dtype=jnp.float32),
        )
        result = normalizer.normalize_with_diagnostics(state, obs)
        assert isinstance(result.state, EMANormalizerState)
        assert bool(result.update_applied)
        chex.assert_trees_all_close(result.state.mean, obs)
        chex.assert_trees_all_close(
            result.state.var,
            jnp.full_like(obs, normalizer._epsilon),
        )
        chex.assert_trees_all_close(result.normalized, jnp.zeros_like(obs))

    def test_zero_decay_preserves_finite_update_arithmetic(self) -> None:
        """Finite zero-decay updates retain the established rounding path."""
        normalizer = EMANormalizer(decay=0.0)
        state = normalizer.normalize(
            normalizer.init(1),
            jnp.array([0.0], dtype=jnp.float32),
        )[1]
        state = state.replace(
            mean=jnp.array([1.0e20], dtype=jnp.float32),
            var=jnp.array([7.0], dtype=jnp.float32),
        )
        obs = jnp.array([1.0], dtype=jnp.float32)
        delta = obs - state.mean
        expected_mean = state.mean + delta
        delta2 = obs - expected_mean
        expected_var = jnp.maximum(
            jnp.asarray(0.0, dtype=jnp.float32) * state.var + delta * delta2,
            normalizer._epsilon,
        )

        result = normalizer.normalize_with_diagnostics(state, obs)
        assert isinstance(result.state, EMANormalizerState)
        assert bool(result.update_applied)
        chex.assert_trees_all_equal(result.state.mean, expected_mean)
        chex.assert_trees_all_equal(result.state.var, expected_var)
        assert not bool(jnp.array_equal(result.state.mean, obs))

    def test_zero_decay_config_does_not_relax_nonzero_persisted_decay(self) -> None:
        """A host/state decay mismatch remains fail-closed with poisoned moments."""
        normalizer = EMANormalizer(decay=0.0)
        state = normalizer.init(1).replace(
            mean=jnp.array([jnp.inf], dtype=jnp.float32),
            var=jnp.array([jnp.inf], dtype=jnp.float32),
            decay=jnp.asarray(0.5, dtype=jnp.float32),
        )

        result = normalizer.normalize_with_diagnostics(
            state,
            jnp.array([2.0], dtype=jnp.float32),
        )
        assert isinstance(result.state, EMANormalizerState)
        assert not bool(result.counter_valid)
        assert not bool(result.update_applied)
        assert bool(jnp.all(jnp.isfinite(result.normalized)))
        chex.assert_trees_all_equal(result.normalized, jnp.zeros(1, dtype=jnp.float32))
        chex.assert_trees_all_equal(result.state.sample_count_words, state.sample_count_words)


class TestWelfordNormalizer:
    """Tests for the WelfordNormalizer class."""

    def test_init_creates_correct_state(self, feature_dim):
        """WelfordNormalizer init should create state with zero mean, unit variance, zero p."""
        normalizer = WelfordNormalizer()
        state = normalizer.init(feature_dim)

        assert isinstance(state, WelfordNormalizerState)
        chex.assert_shape(state.mean, (feature_dim,))
        chex.assert_shape(state.var, (feature_dim,))
        chex.assert_shape(state.p, (feature_dim,))
        chex.assert_trees_all_close(state.mean, jnp.zeros(feature_dim))
        chex.assert_trees_all_close(state.var, jnp.ones(feature_dim))
        chex.assert_trees_all_close(state.p, jnp.zeros(feature_dim))
        assert state.sample_count == 0.0

    def test_var_is_one_when_count_less_than_two(self):
        """Variance should be 1.0 when fewer than 2 samples have been seen."""
        normalizer = WelfordNormalizer()
        state = normalizer.init(5)

        obs = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        _, new_state = normalizer.normalize(state, obs)

        assert new_state.sample_count == 1.0
        chex.assert_trees_all_close(new_state.var, jnp.ones(5))

    def test_converges_to_true_mean_and_var(self):
        """After many samples, mean and var should match sample statistics."""
        normalizer = WelfordNormalizer()
        feature_dim = 5
        state = normalizer.init(feature_dim)

        true_mean = jnp.array([1.0, -2.0, 3.0, 0.5, -1.0])
        true_std = jnp.array([0.5, 1.0, 2.0, 0.3, 1.5])
        standardized = jnp.linspace(-1.5, 1.5, 32 * feature_dim).reshape(
            32, feature_dim
        )
        observations = true_mean + true_std * standardized
        for obs in observations:
            _, state = normalizer.normalize(state, obs)

        expected_mean = jnp.mean(observations, axis=0)
        expected_var = jnp.var(observations, axis=0, ddof=1)

        chex.assert_trees_all_close(state.mean, expected_mean, atol=1e-5)
        chex.assert_trees_all_close(state.var, expected_var, atol=1e-5)

    def test_normalize_returns_finite_values(self, sample_observation):
        """Normalized output should always be finite."""
        normalizer = WelfordNormalizer()
        state = normalizer.init(len(sample_observation))

        normalized, _ = normalizer.normalize(state, sample_observation)
        chex.assert_tree_all_finite(normalized)

    def test_normalize_only_does_not_update_state(self, sample_observation):
        """normalize_only should not modify the state."""
        normalizer = WelfordNormalizer()
        state = normalizer.init(len(sample_observation))

        _, state = normalizer.normalize(state, sample_observation)
        original_count = state.sample_count

        _ = normalizer.normalize_only(state, sample_observation)
        assert state.sample_count == original_count

    def test_update_only_returns_updated_state(self, sample_observation):
        """update_only should return updated state."""
        normalizer = WelfordNormalizer()
        state = normalizer.init(len(sample_observation))

        new_state = normalizer.update_only(state, sample_observation)

        assert isinstance(new_state, WelfordNormalizerState)
        assert new_state.sample_count == 1.0

    def test_p_field_has_correct_shape(self, feature_dim):
        """The p (M2) field should have shape (feature_dim,)."""
        normalizer = WelfordNormalizer()
        state = normalizer.init(feature_dim)
        chex.assert_shape(state.p, (feature_dim,))


class TestStreamingBatchNormalizer:
    """Tests for the StreamingBatchNormalizer class."""

    def test_init_creates_correct_state(self, feature_dim):
        """StreamingBatchNormalizer init should create running moments."""
        normalizer = StreamingBatchNormalizer(momentum=0.9)
        state = normalizer.init(feature_dim)

        assert isinstance(state, StreamingBatchNormalizerState)
        chex.assert_shape(state.mean, (feature_dim,))
        chex.assert_shape(state.var, (feature_dim,))
        chex.assert_trees_all_close(state.mean, jnp.zeros(feature_dim))
        chex.assert_trees_all_close(state.var, jnp.ones(feature_dim))
        assert state.sample_count == 0.0
        assert state.momentum == 0.9

    def test_normalize_updates_statistics(self, sample_observation):
        """Normalizing should update BatchNorm-style running moments."""
        normalizer = StreamingBatchNormalizer(momentum=0.5)
        state = normalizer.init(len(sample_observation))

        normalized, new_state = normalizer.normalize(state, sample_observation)

        chex.assert_tree_all_finite(normalized)
        assert new_state.sample_count == 1.0
        chex.assert_trees_all_close(new_state.mean, sample_observation)
        chex.assert_trees_all_close(new_state.var, jnp.ones_like(sample_observation))

    def test_roundtrip_config(self):
        """StreamingBatchNormalizer should serialize through the dispatcher."""
        normalizer = StreamingBatchNormalizer(momentum=0.75, epsilon=1e-4)
        config = normalizer.to_config()

        assert config["type"] == "StreamingBatchNormalizer"
        restored = normalizer_from_config(config)
        assert isinstance(restored, StreamingBatchNormalizer)
        assert restored._momentum == 0.75
        assert restored._epsilon == 1e-4

    def test_zero_momentum_preserves_finite_variance_update(self) -> None:
        """The previous mean still defines variance when momentum is zero."""
        normalizer = StreamingBatchNormalizer(momentum=0.0)
        state = normalizer.normalize(
            normalizer.init(2),
            jnp.array([0.0, 0.0], dtype=jnp.float32),
        )[1]
        state = state.replace(
            mean=jnp.array([4.0, -5.0], dtype=jnp.float32),
            var=jnp.array([2.0, 3.0], dtype=jnp.float32),
        )
        obs = jnp.array([1.0, -2.0], dtype=jnp.float32)
        expected_mean = state.momentum * state.mean + (1.0 - state.momentum) * obs
        centered = obs - state.mean
        expected_var = jnp.maximum(
            state.momentum * state.var
            + (1.0 - state.momentum) * (centered * centered),
            normalizer._epsilon,
        )

        result = normalizer.normalize_with_diagnostics(state, obs)
        assert isinstance(result.state, StreamingBatchNormalizerState)
        assert bool(result.update_applied)
        chex.assert_trees_all_equal(result.state.mean, expected_mean)
        chex.assert_trees_all_equal(result.state.var, expected_var)
        assert bool(jnp.all(result.state.var > normalizer._epsilon))

    def test_zero_momentum_recovers_from_nonfinite_unused_variance(self) -> None:
        """Only the zero-scaled previous variance may be nonfinite."""
        normalizer = StreamingBatchNormalizer(momentum=0.0)
        state = normalizer.normalize(
            normalizer.init(2),
            jnp.array([0.0, 0.0], dtype=jnp.float32),
        )[1]
        state = state.replace(
            mean=jnp.array([4.0, -5.0], dtype=jnp.float32),
            var=jnp.full(2, jnp.inf, dtype=jnp.float32),
        )
        obs = jnp.array([1.0, -2.0], dtype=jnp.float32)

        result = normalizer.normalize_with_diagnostics(state, obs)
        assert isinstance(result.state, StreamingBatchNormalizerState)
        assert bool(result.update_applied)
        chex.assert_trees_all_equal(result.state.mean, obs)
        chex.assert_trees_all_equal(result.state.var, (obs - state.mean) ** 2)
        chex.assert_tree_all_finite(result.normalized)

    def test_zero_momentum_rejects_nonfinite_consumed_mean(self) -> None:
        """The previous mean cannot be ignored because variance consumes it."""
        normalizer = StreamingBatchNormalizer(momentum=0.0)
        state = normalizer.normalize(
            normalizer.init(1),
            jnp.array([0.0], dtype=jnp.float32),
        )[1]
        state = state.replace(
            mean=jnp.array([jnp.inf], dtype=jnp.float32),
            var=jnp.array([jnp.inf], dtype=jnp.float32),
        )

        result = normalizer.normalize_with_diagnostics(
            state,
            jnp.array([2.0], dtype=jnp.float32),
        )
        assert isinstance(result.state, StreamingBatchNormalizerState)
        assert bool(result.counter_valid)
        assert not bool(result.update_applied)
        assert bool(jnp.all(jnp.isfinite(result.normalized)))
        chex.assert_trees_all_equal(result.normalized, jnp.zeros(1, dtype=jnp.float32))
        chex.assert_trees_all_equal(result.state.sample_count_words, state.sample_count_words)

    def test_zero_momentum_config_does_not_relax_nonzero_persisted_value(self) -> None:
        """A host/state momentum mismatch remains fail-closed with poisoned moments."""
        normalizer = StreamingBatchNormalizer(momentum=0.0)
        state = normalizer.init(1).replace(
            mean=jnp.array([jnp.inf], dtype=jnp.float32),
            var=jnp.array([jnp.inf], dtype=jnp.float32),
            momentum=jnp.asarray(0.5, dtype=jnp.float32),
        )

        result = normalizer.normalize_with_diagnostics(
            state,
            jnp.array([2.0], dtype=jnp.float32),
        )
        assert isinstance(result.state, StreamingBatchNormalizerState)
        assert not bool(result.counter_valid)
        assert not bool(result.update_applied)
        assert bool(jnp.all(jnp.isfinite(result.normalized)))
        chex.assert_trees_all_equal(result.normalized, jnp.zeros(1, dtype=jnp.float32))
        chex.assert_trees_all_equal(result.state.sample_count_words, state.sample_count_words)


class TestNormalizerABC:
    """Tests that both normalizers satisfy the ABC contract."""

    @pytest.mark.parametrize(
        "normalizer_cls",
        [EMANormalizer, WelfordNormalizer, StreamingBatchNormalizer],
    )
    def test_is_normalizer_subclass(self, normalizer_cls):
        """All normalizers should be subclasses of Normalizer."""
        assert issubclass(normalizer_cls, Normalizer)

    @pytest.mark.parametrize(
        "normalizer",
        [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
        ids=["EMA", "Welford", "StreamingBatch"],
    )
    def test_init_returns_state_with_required_fields(self, normalizer, feature_dim):
        """All normalizer states should have mean, var, and sample_count."""
        state = normalizer.init(feature_dim)

        assert hasattr(state, "mean")
        assert hasattr(state, "var")
        assert hasattr(state, "sample_count")
        chex.assert_shape(state.mean, (feature_dim,))
        chex.assert_shape(state.var, (feature_dim,))

    @pytest.mark.parametrize(
        "normalizer",
        [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
        ids=["EMA", "Welford", "StreamingBatch"],
    )
    def test_normalize_returns_tuple(self, normalizer, sample_observation):
        """normalize should return (array, state) tuple."""
        state = normalizer.init(len(sample_observation))
        result = normalizer.normalize(state, sample_observation)

        assert isinstance(result, tuple)
        assert len(result) == 2

    @pytest.mark.parametrize(
        "normalizer",
        [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
        ids=["EMA", "Welford", "StreamingBatch"],
    )
    def test_normalize_only_returns_array(self, normalizer, sample_observation):
        """normalize_only should return just an array."""
        state = normalizer.init(len(sample_observation))
        _, state = normalizer.normalize(state, sample_observation)
        result = normalizer.normalize_only(state, sample_observation)
        chex.assert_tree_all_finite(result)

    @pytest.mark.parametrize(
        "normalizer",
        [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
        ids=["EMA", "Welford", "StreamingBatch"],
    )
    def test_update_only_increments_count(self, normalizer, sample_observation):
        """update_only should increment sample_count."""
        state = normalizer.init(len(sample_observation))
        new_state = normalizer.update_only(state, sample_observation)
        assert new_state.sample_count == 1.0

    @pytest.mark.parametrize(
        "normalizer",
        [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
        ids=["EMA", "Welford", "StreamingBatch"],
    )
    def test_update_rejects_observation_dimension_drift(self, normalizer) -> None:
        """An update cannot broadcast an observation into a new state schema."""
        state = normalizer.init(1)
        mismatched = jnp.asarray([1.0, 2.0], dtype=jnp.float32)

        with pytest.raises(ValueError, match="observation shape"):
            normalizer.normalize_with_diagnostics(state, mismatched)

    @pytest.mark.parametrize(
        "normalizer",
        [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
        ids=["EMA", "Welford", "StreamingBatch"],
    )
    def test_normalize_only_rejects_observation_dimension_drift(self, normalizer) -> None:
        """Inference cannot silently broadcast an observation across features."""
        state = normalizer.init(1)
        mismatched = jnp.asarray([1.0, 2.0], dtype=jnp.float32)

        with pytest.raises(ValueError, match="observation shape"):
            normalizer.normalize_only(state, mismatched)

    @pytest.mark.parametrize(
        "normalizer",
        [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
        ids=["EMA", "Welford", "StreamingBatch"],
    )
    @pytest.mark.parametrize(
        "method_name",
        ["normalize_only", "normalize_with_diagnostics"],
    )
    def test_paths_reject_variance_shape_drift(
        self,
        normalizer,
        method_name: str,
    ) -> None:
        """A persisted variance cannot broadcast into a new feature schema."""
        state = normalizer.init(1).replace(var=jnp.ones(2, dtype=jnp.float32))
        observation = jnp.ones(1, dtype=jnp.float32)

        with pytest.raises(ValueError, match="variance shape"):
            getattr(normalizer, method_name)(state, observation)

    @pytest.mark.parametrize(
        "method_name",
        ["normalize_only", "normalize_with_diagnostics"],
    )
    def test_welford_paths_reject_accumulator_shape_drift(
        self,
        method_name: str,
    ) -> None:
        """The persisted Welford accumulator shares the feature schema."""
        normalizer = WelfordNormalizer()
        state = normalizer.init(1).replace(p=jnp.zeros(2, dtype=jnp.float32))

        with pytest.raises(ValueError, match="accumulator shape"):
            getattr(normalizer, method_name)(
                state,
                jnp.ones(1, dtype=jnp.float32),
            )

    @pytest.mark.parametrize(
        "normalizer",
        [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
        ids=["EMA", "Welford", "StreamingBatch"],
    )
    def test_inf_observation_holds_finite_statistics(self, normalizer) -> None:
        """Inf observation minus an inf mean is inf-inf = NaN.

        Fail-closed: skip the statistics update and keep the previous finite
        mean/variance so later finite samples are not poisoned.
        """
        state = normalizer.init(2)
        inf_obs = jnp.array([jnp.inf, 1.0], dtype=jnp.float32)
        rejected = normalizer.normalize_with_diagnostics(state, inf_obs)
        out, held = rejected.normalized, rejected.state
        assert not bool(rejected.update_applied)
        assert bool(jnp.all(jnp.isfinite(out)))
        assert bool(jnp.all(jnp.isfinite(held.mean)))
        assert bool(jnp.all(jnp.isfinite(held.var)))
        chex.assert_trees_all_close(held.mean, state.mean)
        chex.assert_trees_all_close(held.var, state.var)
        assert int(held.sample_count) == int(state.sample_count)

        finite_obs = jnp.array([0.0, 2.0], dtype=jnp.float32)
        accepted = normalizer.normalize_with_diagnostics(held, finite_obs)
        out2, recovered = accepted.normalized, accepted.state
        assert bool(accepted.update_applied)
        assert bool(jnp.all(jnp.isfinite(out2)))
        assert bool(jnp.all(jnp.isfinite(recovered.mean)))
        assert bool(jnp.all(jnp.isfinite(recovered.var)))
        assert int(recovered.sample_count) == 1

    @pytest.mark.parametrize(
        "normalizer",
        [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
        ids=["EMA", "Welford", "StreamingBatch"],
    )
    def test_finite_overflow_is_not_rewritten_to_zero(self, normalizer) -> None:
        """Finite arithmetic overflow remains visible to downstream gates."""
        state = normalizer.init(1)
        max_f32 = jnp.finfo(jnp.float32).max
        state = state.replace(mean=jnp.array([-max_f32], dtype=jnp.float32))
        out = normalizer.normalize_only(state, jnp.array([max_f32], dtype=jnp.float32))
        assert not bool(jnp.isfinite(out[0]))
        assert float(out[0]) != 0.0

    @pytest.mark.parametrize(
        "normalizer",
        [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
        ids=["EMA", "Welford", "StreamingBatch"],
    )
    def test_normalize_only_opposite_extremes_keep_representable_quotient(
        self, normalizer
    ) -> None:
        """The subtraction overflows before the quotient does at large var.

        With var at float32 max, std is about 1.84e19, so the true
        normalized value for opposite extremes is about 3.69e19 and
        representable; only the intermediate difference overflows.
        """
        max_f32 = float(jnp.finfo(jnp.float32).max)
        state = normalizer.init(1).replace(
            mean=jnp.array([-max_f32], dtype=jnp.float32),
            var=jnp.array([max_f32], dtype=jnp.float32),
        )
        out = normalizer.normalize_only(
            state, jnp.array([max_f32], dtype=jnp.float32)
        )
        expected = (2.0 * max_f32) / (max_f32**0.5 + normalizer._epsilon)
        assert bool(jnp.isfinite(out[0]))
        chex.assert_trees_all_close(
            out,
            jnp.array([expected], dtype=jnp.float32),
            rtol=1e-6,
        )

    def test_refused_update_fallback_keeps_representable_quotient(self) -> None:
        """The diagnostics fallback shares the halved-difference quotient."""
        normalizer = EMANormalizer()
        max_f32 = float(jnp.finfo(jnp.float32).max)
        state = normalizer.init(1).replace(
            mean=jnp.array([-max_f32], dtype=jnp.float32),
            var=jnp.array([max_f32], dtype=jnp.float32),
        )
        result = normalizer.normalize_with_diagnostics(
            state, jnp.array([max_f32], dtype=jnp.float32)
        )
        expected = (2.0 * max_f32) / (max_f32**0.5 + normalizer._epsilon)
        assert not bool(result.update_applied)
        assert bool(jnp.isfinite(result.normalized[0]))
        chex.assert_trees_all_close(
            result.normalized,
            jnp.array([expected], dtype=jnp.float32),
            rtol=1e-6,
        )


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


class TestNormalizerScalarSpoofRejection:
    """``epsilon``/``decay``/``momentum`` must reject ``__class__``-spoofed reals.

    ``isinstance(value, Real)`` consults the overridable ``__class__``
    attribute, so an object that only lies about its class via a
    ``__class__`` property previously passed validation even though its
    actual type is not a registered ``Real``.
    """

    @pytest.mark.parametrize(
        ("ctor", "field"),
        [
            (EMANormalizer, "epsilon"),
            (EMANormalizer, "decay"),
            (StreamingBatchNormalizer, "epsilon"),
            (StreamingBatchNormalizer, "momentum"),
            (WelfordNormalizer, "epsilon"),
        ],
        ids=[
            "ema-epsilon",
            "ema-decay",
            "streaming-epsilon",
            "streaming-momentum",
            "welford-epsilon",
        ],
    )
    def test_rejects_class_spoofed_real_field(self, ctor, field) -> None:
        """A well-behaved ``__class__``-spoofed real must not be accepted."""
        in_domain = {"epsilon": 1e-6, "decay": 0.5, "momentum": 0.5}[field]
        with pytest.raises(TypeError, match="must be a finite real number"):
            ctor(**{field: _FloatSpoof(in_domain)})

    @pytest.mark.parametrize(
        ("ctor", "field"),
        [
            (EMANormalizer, "epsilon"),
            (EMANormalizer, "decay"),
            (StreamingBatchNormalizer, "epsilon"),
            (StreamingBatchNormalizer, "momentum"),
            (WelfordNormalizer, "epsilon"),
        ],
        ids=[
            "ema-epsilon",
            "ema-decay",
            "streaming-epsilon",
            "streaming-momentum",
            "welford-epsilon",
        ],
    )
    def test_raising_spoofed_field_stays_a_type_error(self, ctor, field) -> None:
        """A spoof with a raising ``__float__`` must not leak its raw exception."""
        with pytest.raises(TypeError, match="must be a finite real number"):
            ctor(**{field: _RaisingFloatSpoof()})

    def test_rejects_bool_epsilon(self) -> None:
        with pytest.raises(TypeError, match="epsilon must be a finite real number"):
            EMANormalizer(epsilon=True)

    def test_rejects_bool_decay(self) -> None:
        with pytest.raises(TypeError, match="decay must be a finite real number"):
            EMANormalizer(decay=False)

    def test_rejects_bool_momentum(self) -> None:
        with pytest.raises(TypeError, match="momentum must be a finite real number"):
            StreamingBatchNormalizer(momentum=True)

    def test_accepts_genuine_numpy_scalar_decay(self) -> None:
        """A real (non-spoofed) numpy scalar type must remain accepted."""
        np = pytest.importorskip("numpy")
        normalizer = EMANormalizer(decay=np.float64(0.75))
        assert normalizer._decay == pytest.approx(0.75)

    def test_accepts_genuine_int_momentum(self) -> None:
        """A real (non-spoofed) int must remain accepted and coerced to float."""
        normalizer = StreamingBatchNormalizer(momentum=1)
        assert normalizer._momentum == 1.0


class _UnstableReal:
    """A genuinely ``Real``-registered scalar whose ``__float__`` is not
    idempotent: it reports one value on its first call and a different,
    out-of-contract value on every call after that.

    Unlike ``_FloatSpoof`` above (which lies about its *class* via a
    ``__class__`` property but always converts to the same constant), this
    object is a real ``numbers.Real`` registrant that lies about its *value*
    across repeated conversions. A validator that calls ``float(value)``
    once to check finiteness/range and again, separately, to obtain the
    value it stores is trusting this object to answer consistently; nothing
    enforces that.
    """

    def __init__(self, first_value: float, later_value: float) -> None:
        self._first_value = first_value
        self._later_value = later_value
        self.calls = 0

    def __float__(self) -> float:
        self.calls += 1
        return self._first_value if self.calls == 1 else self._later_value

    # Full comparison protocol, delegating to __float__, so a validator
    # that checks this object with ordinary comparisons (rather than an
    # eager float() call) still drives it through the same divergent path.
    def __le__(self, other: object) -> bool:
        return float(self) <= other  # type: ignore[operator]

    def __ge__(self, other: object) -> bool:
        return float(self) >= other  # type: ignore[operator]

    def __lt__(self, other: object) -> bool:
        return float(self) < other  # type: ignore[operator]

    def __gt__(self, other: object) -> bool:
        return float(self) > other  # type: ignore[operator]

    def __eq__(self, other: object) -> bool:
        return float(self) == other

    def __hash__(self) -> int:
        return hash(float(self))


numbers.Real.register(_UnstableReal)


class TestNormalizerScalarSingleConversion:
    """``epsilon``/``decay``/``momentum`` must be converted exactly once.

    Regression for the gap left by ``TestNormalizerScalarSpoofRejection``
    above: that class closed ``__class__``-property spoofing but a genuinely
    ``Real``-registered object with a non-idempotent ``__float__`` was still
    accepted, with the *stored* field coming from a later, unchecked
    conversion call rather than the value that was actually validated.
    """

    @pytest.mark.parametrize(
        ("ctor", "field", "in_domain"),
        [
            (EMANormalizer, "decay", 0.5),
            (StreamingBatchNormalizer, "momentum", 0.5),
            (EMANormalizer, "epsilon", 1e-6),
        ],
        ids=["ema-decay", "streaming-momentum", "ema-epsilon"],
    )
    def test_converts_exactly_once(self, ctor, field, in_domain) -> None:
        """The constructor must never read the scalar more than once."""
        spoof = _UnstableReal(in_domain, in_domain * 1000.0 + 1000.0)
        normalizer = ctor(**{field: spoof})
        assert spoof.calls == 1, (
            f"{field} was converted {spoof.calls} times; a validator that "
            "checks one conversion and stores a later one lets a hostile "
            "Real-registered scalar diverge between what was validated and "
            "what is actually stored"
        )
        assert getattr(normalizer, f"_{field}") == in_domain

    @pytest.mark.parametrize(
        ("normalizer_type", "field", "declared", "later"),
        [
            (
                "EMANormalizer",
                "decay",
                (1.0, "ema-zero-mean-unit-variance-prior-cumulative-float32-fail-stop-at-2p24"),
                0.5,
            ),
            (
                "EMANormalizer",
                "decay",
                (0.5, "ema-zero-mean-unit-variance-prior-bounded-recency"),
                1.0,
            ),
            ("StreamingBatchNormalizer", "momentum", (1.0, "static-after-first"), 0.5),
            ("StreamingBatchNormalizer", "momentum", (0.5, "bounded-recency"), 1.0),
        ],
        ids=["ema-cumulative", "ema-bounded", "streaming-static", "streaming-bounded"],
    )
    def test_from_config_semantics_check_uses_the_stored_conversion(
        self,
        normalizer_type: str,
        field: str,
        declared: tuple[float, str],
        later: float,
    ) -> None:
        """The loader cannot validate one conversion and construct from another."""
        first, semantics = declared
        spoof = _UnstableReal(first, later)
        normalizer = normalizer_from_config(
            {"type": normalizer_type, field: spoof, "estimator_semantics": semantics}
        )
        assert spoof.calls == 1
        assert getattr(normalizer, f"_{field}") == first
        assert normalizer.to_config()["estimator_semantics"] == semantics

    @pytest.mark.parametrize(
        ("normalizer_type", "field"),
        [("EMANormalizer", "decay"), ("StreamingBatchNormalizer", "momentum")],
        ids=["ema-decay", "streaming-momentum"],
    )
    def test_from_config_type_gates_before_semantics_conversion(
        self,
        normalizer_type: str,
        field: str,
    ) -> None:
        """A spoofed scalar's hook must not run before the loader's type gate."""
        with pytest.raises(TypeError, match="must be a finite real number"):
            normalizer_from_config({"type": normalizer_type, field: _RaisingFloatSpoof()})


class TestNormalizerEpsilonFloat32Domain:
    """The numerical stabilizer must survive at its float32 execution sink."""

    @pytest.mark.parametrize(
        "normalizer_cls",
        [EMANormalizer, WelfordNormalizer, StreamingBatchNormalizer],
        ids=["ema", "welford", "streaming-batch"],
    )
    @pytest.mark.parametrize(
        "epsilon",
        [
            pytest.param(1e-100, id="underflows-to-zero"),
            pytest.param(
                float(np.nextafter(np.finfo(np.float32).tiny, np.float32(0.0))),
                id="subnormal-flushes-to-zero",
            ),
            pytest.param(1e100, id="overflows-to-infinity"),
        ],
    )
    def test_rejects_epsilon_outside_positive_normal_float32(
        self,
        normalizer_cls,
        epsilon: float,
    ) -> None:
        with pytest.raises(ValueError, match="epsilon"):
            normalizer_cls(epsilon=epsilon)

    @pytest.mark.parametrize(
        "epsilon",
        [
            pytest.param(float(np.finfo(np.float32).tiny), id="minimum-normal"),
            pytest.param(float(np.finfo(np.float32).max), id="maximum-finite"),
        ],
    )
    def test_accepts_inclusive_normal_float32_boundaries(self, epsilon: float) -> None:
        normalizer = EMANormalizer(epsilon=epsilon)

        assert normalizer.to_config()["epsilon"] == epsilon


class TestNormalizerFeatureDimValidation:
    @pytest.mark.parametrize(
        "normalizer",
        [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
        ids=["ema", "welford", "streaming-batch"],
    )
    @pytest.mark.parametrize(
        "feature_dim",
        [
            pytest.param(True, id="bool"),
            pytest.param(np.bool_(True), id="numpy-bool"),
            pytest.param(1.5, id="float"),
            pytest.param(np.float32(4), id="numpy-float"),
            pytest.param(0, id="zero"),
            pytest.param(-1, id="negative"),
            pytest.param(2**31, id="int32-overflow"),
            pytest.param("4", id="string"),
            pytest.param([4], id="list"),
        ],
    )
    def test_init_rejects_invalid_feature_dim(self, normalizer, feature_dim: object) -> None:
        with pytest.raises(ValueError, match="feature_dim"):
            normalizer.init(feature_dim)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "integer_type",
        [int, np.int32, np.longlong, np.ulonglong],
        ids=["builtin", "numpy-int32", "numpy-longlong", "numpy-ulonglong"],
    )
    def test_init_accepts_and_canonicalizes_supported_integer_families(
        self,
        integer_type: type,
    ) -> None:
        for normalizer in (
            EMANormalizer(),
            WelfordNormalizer(),
            StreamingBatchNormalizer(),
        ):
            state = normalizer.init(integer_type(4))
            chex.assert_shape(state.mean, (4,))
            chex.assert_shape(state.var, (4,))

    def test_init_rejects_hostile_integer_subclasses(self) -> None:
        class LyingInt(int):
            def __index__(self) -> int:
                return 4

        for normalizer in (
            EMANormalizer(),
            WelfordNormalizer(),
            StreamingBatchNormalizer(),
        ):
            with pytest.raises(ValueError, match="feature_dim"):
                normalizer.init(LyingInt(-1))

    @pytest.mark.parametrize(
        "integer_type",
        tuple(
            dict.fromkeys(
                np.dtype(code).type
                for code in ("b", "B", "h", "H", "i", "I", "l", "L", "q", "Q")
            )
        ),
    )
    def test_init_accepts_every_dtype_derived_numpy_integer_type(
        self, integer_type: type
    ) -> None:
        for normalizer in (
            EMANormalizer(),
            WelfordNormalizer(),
            StreamingBatchNormalizer(),
        ):
            state = normalizer.init(integer_type(4))
            chex.assert_shape(state.mean, (4,))

    def test_invalid_feature_dim_never_interpolates_hostile_repr(self) -> None:
        class ClassSpoof:
            @property
            def __class__(self) -> type[int]:  # type: ignore[override]
                return int

            def __repr__(self) -> str:
                raise RuntimeError("repr must not run")

        value = ClassSpoof()
        for normalizer in (
            EMANormalizer(),
            WelfordNormalizer(),
            StreamingBatchNormalizer(),
        ):
            with pytest.raises(ValueError, match="feature_dim"):
                normalizer.init(value)  # type: ignore[arg-type]


class TestNormalizerStateNbytesFormulaValidation:
    @pytest.mark.parametrize(
        "feature_dim",
        [True, np.bool_(True), 0, -1, 1.5, np.float32(4), 2**31, "4", [4]],
    )
    def test_formula_matches_initializer_feature_dim_rejections(
        self, feature_dim: object
    ) -> None:
        with pytest.raises(ValueError, match="feature_dim"):
            normalizer_state_nbytes_formula(
                "EMANormalizer", feature_dim  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        "integer_type",
        tuple(
            dict.fromkeys(
                [
                    int,
                    *(
                        np.dtype(code).type
                        for code in ("b", "B", "h", "H", "i", "I", "l", "L", "q", "Q")
                    ),
                ]
            )
        ),
    )
    def test_formula_accepts_all_supported_integer_types(self, integer_type: type) -> None:
        assert normalizer_state_nbytes_formula("EMANormalizer", integer_type(4)) == 48

    def test_formula_accepts_int32_max_without_allocating(self) -> None:
        maximum = 2**31 - 1
        assert normalizer_state_nbytes_formula("EMANormalizer", maximum) == 8 * maximum + 16
        assert normalizer_state_nbytes_formula("WelfordNormalizer", maximum) == (
            12 * maximum + 12
        )

    def test_formula_rejects_class_spoof_without_calling_repr(self) -> None:
        class ClassSpoof:
            @property
            def __class__(self) -> type[int]:  # type: ignore[override]
                return int

            def __repr__(self) -> str:
                raise RuntimeError("repr must not run")

        with pytest.raises(ValueError, match="feature_dim"):
            normalizer_state_nbytes_formula(
                "EMANormalizer", ClassSpoof()  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("momentum", [0.99, 0.9, 1.0])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_streaming_batch_finite_weighted_variance_before_square(compiled, momentum, sign):
    import jax

    normalizer = StreamingBatchNormalizer(momentum=momentum)
    state = normalizer.update_only(normalizer.init(1), jnp.zeros(1, dtype=jnp.float32))
    observation = jnp.asarray([sign * 2e19], dtype=jnp.float32)
    update = normalizer.normalize_with_diagnostics
    if compiled:
        update = jax.jit(update)
    result = update(state, observation)
    stored_momentum = float(state.momentum)
    expected_var = stored_momentum + (1.0 - stored_momentum) * float(observation[0]) ** 2
    assert bool(result.update_applied)
    assert int(result.state.sample_count) == 2
    np.testing.assert_allclose(result.state.var, [expected_var], rtol=3e-6, atol=0)
    np.testing.assert_allclose(
        result.state.mean, (1.0 - stored_momentum) * np.asarray(observation), rtol=3e-6
    )
    assert bool(jnp.all(jnp.isfinite(result.normalized)))



@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "normalizer",
    [
        pytest.param(EMANormalizer(decay=0.99), id="ema"),
        pytest.param(WelfordNormalizer(), id="welford"),
        pytest.param(StreamingBatchNormalizer(momentum=0.99), id="streaming-batch"),
    ],
)
def test_negative_variance_state_is_refused_with_finite_zeros(compiled, normalizer):
    """A finite-but-negative variance is impossible state, not a usable one.

    The legacy migration already rejects negative variance, but the
    diagnostics path only checked finiteness, so a refused update returned
    ``sqrt`` NaNs as the normalized output for finite observations instead
    of failing closed to zeros.
    """
    import jax

    state = normalizer.init(1).replace(var=jnp.asarray([-1.0], dtype=jnp.float32))
    observation = jnp.asarray([0.5], dtype=jnp.float32)
    update = normalizer.normalize_with_diagnostics
    if compiled:
        update = jax.jit(update)
    result = update(state, observation)

    assert not bool(result.update_applied)
    chex.assert_trees_all_equal(result.state, state)
    chex.assert_trees_all_equal(result.normalized, jnp.zeros(1, dtype=jnp.float32))

    # Control: the same state with a physical variance updates normally.
    healthy = normalizer.init(1)
    control = update(healthy, observation)
    assert bool(control.update_applied)
    assert bool(jnp.all(jnp.isfinite(control.normalized)))


@pytest.mark.parametrize("compiled", [False, True])
def test_negative_welford_accumulator_is_refused_with_finite_zeros(compiled):
    """A negative Welford M2 accumulator must not leak NaN through the update."""
    import jax

    normalizer = WelfordNormalizer()
    state = normalizer.init(1).replace(p=jnp.asarray([-1.0], dtype=jnp.float32))
    observation = jnp.asarray([0.5], dtype=jnp.float32)
    update = normalizer.normalize_with_diagnostics
    if compiled:
        update = jax.jit(update)
    result = update(state, observation)

    assert not bool(result.update_applied)
    chex.assert_trees_all_equal(result.state, state)
    chex.assert_trees_all_equal(result.normalized, jnp.zeros(1, dtype=jnp.float32))


@pytest.mark.parametrize(
    "normalizer",
    [EMANormalizer(), WelfordNormalizer(), StreamingBatchNormalizer()],
    ids=["ema", "welford", "streaming_batch"],
)
def test_float64_observation_under_x64_keeps_float32_compute_dtype(normalizer) -> None:
    """A float64 observation must not promote the float32 statistics under x64.

    Under ``jax_enable_x64`` an un-coerced float64 observation promotes the
    committed ``mean``/``var``/``p`` leaves inside the accepted branch while
    the refused branch returns the float32 ``state``, so ``jnp.lax.cond``
    raises instead of committing or refusing.
    """
    import jax

    def run(observation):
        state = normalizer.init(3)
        result = normalizer.normalize_with_diagnostics(state, observation)
        return result, normalizer.normalize_only(result.state, observation)

    values = [0.5, -1.25, 2.0]
    expected = run(jnp.asarray(values, dtype=jnp.float32))
    with jax.enable_x64():
        float64_observation = jnp.asarray(values, dtype=jnp.float64)
        assert float64_observation.dtype == jnp.float64
        result = run(float64_observation)

    chex.assert_trees_all_equal_dtypes(result, expected)
    chex.assert_trees_all_equal(result, expected)
    for leaf in jax.tree.leaves(result):
        if isinstance(leaf, jnp.ndarray) and jnp.issubdtype(leaf.dtype, jnp.floating):
            assert leaf.dtype == jnp.float32


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    ("normalizer", "observation_value"),
    [
        pytest.param(EMANormalizer(decay=0.99), 5e19, id="ema"),
        pytest.param(WelfordNormalizer(), 3e19, id="welford"),
        pytest.param(StreamingBatchNormalizer(momentum=0.99), 3e20, id="streaming-batch"),
    ],
)
def test_rollback_on_candidate_variance_overflow_normalizes_against_retained_state(
    compiled: bool,
    normalizer: EMANormalizer | WelfordNormalizer | StreamingBatchNormalizer,
    observation_value: float,
) -> None:
    """A rolled-back moment overflow must normalize with retained state, not rejected inf var."""
    import jax

    state = normalizer.update_only(normalizer.init(1), jnp.zeros(1, dtype=jnp.float32))
    observation = jnp.asarray([observation_value], dtype=jnp.float32)
    expected = normalizer.normalize_only(state, observation)
    assert bool(jnp.all(jnp.isfinite(expected)))
    assert float(expected[0]) > 1e18

    update = normalizer.normalize_with_diagnostics
    if compiled:
        update = jax.jit(update)
    result = update(state, observation)

    assert not bool(result.update_applied)
    chex.assert_trees_all_equal(result.state, state)
    chex.assert_trees_all_equal(result.normalized, expected)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(
    "normalizer",
    [
        pytest.param(EMANormalizer(decay=0.99), id="ema"),
        pytest.param(WelfordNormalizer(), id="welford"),
        pytest.param(StreamingBatchNormalizer(momentum=1.0), id="streaming-batch"),
    ],
)
def test_rollback_on_candidate_mean_and_var_overflow_matches_retained_normalize_only(
    compiled: bool,
    normalizer: EMANormalizer | WelfordNormalizer | StreamingBatchNormalizer,
) -> None:
    """When both candidate mean and variance overflow, rollback must not leak NaN."""
    import jax

    max_f32 = float(np.finfo(np.float32).max)
    state = normalizer.update_only(normalizer.init(1), jnp.zeros(1, dtype=jnp.float32)).replace(
        mean=jnp.asarray([-max_f32], dtype=jnp.float32),
        var=jnp.asarray([1.0], dtype=jnp.float32),
    )
    observation = jnp.asarray([max_f32], dtype=jnp.float32)
    expected = normalizer.normalize_only(state, observation)
    assert bool(jnp.isposinf(expected[0]))

    update = normalizer.normalize_with_diagnostics
    if compiled:
        update = jax.jit(update)
    result = update(state, observation)

    assert not bool(result.update_applied)
    chex.assert_trees_all_equal(result.state, state)
    assert not bool(jnp.any(jnp.isnan(result.normalized)))
    chex.assert_trees_all_equal(result.normalized, expected)


@pytest.mark.parametrize("compiled", [False, True])
def test_zero_decay_refused_update_with_nonfinite_state_returns_finite_zeros(
    compiled: bool,
) -> None:
    """A zero-decay normalizer that cannot update must not normalize with poisoned moments."""
    import jax

    normalizer = EMANormalizer(decay=0.0)
    max_u32 = np.uint32(0xFFFFFFFF)
    state = normalizer.init(1).replace(
        mean=jnp.asarray([jnp.inf], dtype=jnp.float32),
        var=jnp.asarray([jnp.inf], dtype=jnp.float32),
        sample_count=jnp.asarray(2**31 - 1, dtype=jnp.int32),
        sample_count_words=jnp.asarray([max_u32, max_u32], dtype=jnp.uint32),
    )
    observation = jnp.asarray([1.0], dtype=jnp.float32)
    update = normalizer.normalize_with_diagnostics
    if compiled:
        update = jax.jit(update)
    result = update(state, observation)

    assert not bool(result.update_applied)
    chex.assert_trees_all_equal(result.state, state)
    assert bool(jnp.all(jnp.isfinite(result.normalized)))
    chex.assert_trees_all_equal(result.normalized, jnp.zeros(1, dtype=jnp.float32))
