"""Tests for the MixedHorde per-demon routing learner.

The :class:`MixedHorde` routes each demon at construction time based on
its ``gamma * lamda`` product:

- ``gamma * lamda == 0`` -> shared trunk path (:class:`HordeLearner`).
- ``gamma * lamda > 0`` -> independent-trunk path
  (:class:`IndependentDemonHorde`).

These tests verify the two edge cases (all-shared, all-independent)
reduce numerically to the corresponding standalone learner, that mixed
configs run without trunk-trace assertion errors, and that
``to_config`` / ``from_config`` round-trip preserves all settings.
"""

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework import (
    DemonType,
    GVFSpec,
    HordeLearner,
    MixedHorde,
    MixedHordeLearningResult,
    ObGDBounding,
    create_horde_spec,
    run_horde_learning_loop,
    run_mixed_horde_learning_loop,
)
from alberta_framework.core.horde import MixedHordeState
from alberta_framework.core.independent_demon_horde import (
    IndependentDemonHorde,
    run_independent_horde_learning_loop,
)

# =============================================================================
# Helpers
# =============================================================================


def _gamma0_demon(name: str, idx: int) -> GVFSpec:
    return GVFSpec(
        name=name,
        demon_type=DemonType.PREDICTION,
        gamma=0.0,
        lamda=0.0,
        cumulant_index=idx,
    )


def _temporal_demon(name: str, idx: int, gamma: float, lamda: float) -> GVFSpec:
    return GVFSpec(
        name=name,
        demon_type=DemonType.PREDICTION,
        gamma=gamma,
        lamda=lamda,
        cumulant_index=idx,
    )


def _random_walk_arrays(
    *,
    num_steps: int,
    feature_dim: int,
    n_demons: int,
    seed: int,
) -> tuple[chex.Array, chex.Array, chex.Array]:
    """Generate observations, cumulants, next_observations for a random walk."""
    key = jr.key(seed)
    k1, k2 = jr.split(key)
    observations = jr.normal(k1, (num_steps, feature_dim))
    cumulants = jr.normal(k2, (num_steps, n_demons))
    next_observations = jnp.concatenate(
        [observations[1:], observations[:1]], axis=0
    )
    return observations, cumulants, next_observations


# =============================================================================
# Routing partition
# =============================================================================


class TestRouting:
    """Routing indices match the gamma*lamda partition."""

    def test_all_shared_when_gamma_lamda_zero(self) -> None:
        demons = [_gamma0_demon(f"d{i}", i) for i in range(3)]
        spec = create_horde_spec(demons)
        horde = MixedHorde(horde_spec=spec, hidden_sizes=(8,), sparsity=0.0)
        assert horde.shared_indices == (0, 1, 2)
        assert horde.independent_indices == ()
        assert horde.shared_horde is not None
        assert horde.independent_horde is None

    def test_all_independent_when_gamma_lamda_positive(self) -> None:
        demons = [
            _temporal_demon(f"d{i}", i, gamma=0.9, lamda=0.5) for i in range(3)
        ]
        spec = create_horde_spec(demons)
        horde = MixedHorde(horde_spec=spec, hidden_sizes=(8,), sparsity=0.0)
        assert horde.shared_indices == ()
        assert horde.independent_indices == (0, 1, 2)
        assert horde.shared_horde is None
        assert horde.independent_horde is not None

    def test_mixed_partition(self) -> None:
        demons = [
            _gamma0_demon("d0", 0),
            _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
            _gamma0_demon("d2", 2),
            _temporal_demon("d3", 3, gamma=0.5, lamda=0.5),
        ]
        spec = create_horde_spec(demons)
        horde = MixedHorde(horde_spec=spec, hidden_sizes=(8,), sparsity=0.0)
        assert horde.shared_indices == (0, 2)
        assert horde.independent_indices == (1, 3)
        assert horde.shared_horde is not None
        assert horde.independent_horde is not None


# =============================================================================
# Numerical equivalence: all-gamma*lamda=0 mixed == HordeLearner
# =============================================================================


class TestAllSharedEqualsHordeLearner:
    """All-shared MixedHorde matches HordeLearner exactly."""

    def test_update_saturates_step_count_at_int32_max(self) -> None:
        spec = create_horde_spec([_gamma0_demon("d0", 0)])
        horde = MixedHorde(horde_spec=spec, hidden_sizes=(4,), sparsity=0.0)
        state = horde.init(2, jr.key(0)).replace(
            step_count=jnp.asarray(2**31 - 1, dtype=jnp.int32)
        )

        result = horde.update(
            state,
            jnp.asarray([1.0, 0.0]),
            jnp.asarray([1.0]),
            jnp.asarray([0.0, 1.0]),
        )

        assert bool(result.update_applied)
        assert int(result.state.step_count) == 2**31 - 1

    def test_predictions_match(self) -> None:
        demons = [_gamma0_demon(f"d{i}", i) for i in range(3)]
        spec = create_horde_spec(demons)

        common_kwargs = {
            "horde_spec": spec,
            "hidden_sizes": (16,),
            "step_size": 1.0,
            "sparsity": 0.0,
            "bounder": ObGDBounding(kappa=2.0),
        }
        mixed = MixedHorde(**common_kwargs)
        shared = HordeLearner(**common_kwargs)

        key = jr.key(11)
        m_state = mixed.init(5, key)
        s_state = shared.init(5, key)

        obs = jnp.array([1.0, -0.5, 0.3, 0.2, -0.8])
        m_preds = mixed.predict(m_state, obs)
        s_preds = shared.predict(s_state, obs)

        chex.assert_trees_all_close(m_preds, s_preds)

    def test_random_walk_matches_horde_learner(self) -> None:
        n_demons = 3
        feature_dim = 5
        num_steps = 200
        demons = [_gamma0_demon(f"d{i}", i) for i in range(n_demons)]
        spec = create_horde_spec(demons)

        common_kwargs = {
            "horde_spec": spec,
            "hidden_sizes": (16,),
            "step_size": 0.05,
            "sparsity": 0.0,
            "bounder": ObGDBounding(kappa=2.0),
        }
        mixed = MixedHorde(**common_kwargs)
        shared = HordeLearner(**common_kwargs)

        init_key = jr.key(7)
        observations, cumulants, next_observations = _random_walk_arrays(
            num_steps=num_steps,
            feature_dim=feature_dim,
            n_demons=n_demons,
            seed=42,
        )

        m_state = mixed.init(feature_dim, init_key)
        s_state = shared.init(feature_dim, init_key)

        m_result = run_mixed_horde_learning_loop(
            mixed, m_state, observations, cumulants, next_observations
        )
        s_result = run_horde_learning_loop(
            shared, s_state, observations, cumulants, next_observations
        )

        chex.assert_trees_all_close(
            m_result.per_demon_metrics, s_result.per_demon_metrics, rtol=1e-5
        )
        chex.assert_trees_all_close(
            m_result.td_errors, s_result.td_errors, rtol=1e-5
        )


# =============================================================================
# Numerical equivalence: all-gamma*lamda>0 mixed == IndependentDemonHorde
# =============================================================================


class TestAllIndependentEqualsIndependentDemonHorde:
    """All-independent MixedHorde matches IndependentDemonHorde exactly."""

    def test_predictions_match(self) -> None:
        demons = [
            _temporal_demon(f"d{i}", i, gamma=0.9, lamda=0.5) for i in range(2)
        ]
        spec = create_horde_spec(demons)

        common_kwargs = {
            "horde_spec": spec,
            "hidden_sizes": (16,),
            "step_size": 0.05,
            "sparsity": 0.0,
            "bounder": ObGDBounding(kappa=2.0),
        }
        mixed = MixedHorde(**common_kwargs)
        indep = IndependentDemonHorde(**common_kwargs)

        key = jr.key(13)
        m_state = mixed.init(5, key)
        i_state = indep.init(5, key)

        obs = jnp.array([0.4, -0.7, 0.3, 0.5, -0.2])
        m_preds = mixed.predict(m_state, obs)
        i_preds = indep.predict(i_state, obs)

        chex.assert_trees_all_close(m_preds, i_preds)

    def test_random_walk_matches_independent_horde(self) -> None:
        n_demons = 2
        feature_dim = 5
        num_steps = 200
        demons = [
            _temporal_demon(f"d{i}", i, gamma=0.9, lamda=0.5)
            for i in range(n_demons)
        ]
        spec = create_horde_spec(demons)

        common_kwargs = {
            "horde_spec": spec,
            "hidden_sizes": (16,),
            "step_size": 0.05,
            "sparsity": 0.0,
            "bounder": ObGDBounding(kappa=2.0),
        }
        mixed = MixedHorde(**common_kwargs)
        indep = IndependentDemonHorde(**common_kwargs)

        init_key = jr.key(21)
        observations, cumulants, next_observations = _random_walk_arrays(
            num_steps=num_steps,
            feature_dim=feature_dim,
            n_demons=n_demons,
            seed=99,
        )

        m_state = mixed.init(feature_dim, init_key)
        i_state = indep.init(feature_dim, init_key)

        m_result = run_mixed_horde_learning_loop(
            mixed, m_state, observations, cumulants, next_observations
        )
        i_result = run_independent_horde_learning_loop(
            indep, i_state, observations, cumulants, next_observations
        )

        chex.assert_trees_all_close(
            m_result.per_demon_metrics, i_result.per_demon_metrics, rtol=1e-5
        )
        chex.assert_trees_all_close(
            m_result.td_errors, i_result.td_errors, rtol=1e-5
        )

    def test_rejected_update_has_neutral_trunk_metric_and_recovers_under_jit(
        self,
    ) -> None:
        """An all-independent refusal must not report a successful bound."""
        spec = create_horde_spec(
            [_temporal_demon("temporal", 0, gamma=0.9, lamda=0.5)]
        )
        horde = MixedHorde(
            horde_spec=spec,
            hidden_sizes=(),
            step_size=0.05,
            sparsity=0.0,
        )
        state = horde.init(2, jr.key(23))
        update = jax.jit(horde.update)

        rejected = update(
            state,
            jnp.ones(2, dtype=jnp.float32),
            jnp.array([jnp.inf], dtype=jnp.float32),
            jnp.zeros(2, dtype=jnp.float32),
        )

        assert not bool(rejected.update_applied)
        assert float(rejected.trunk_bounding_metric) == 0.0
        chex.assert_trees_all_close(rejected.state, state)

        recovered = update(
            rejected.state,
            jnp.ones(2, dtype=jnp.float32),
            jnp.array([1.0], dtype=jnp.float32),
            jnp.zeros(2, dtype=jnp.float32),
        )
        assert bool(recovered.update_applied)
        assert float(recovered.trunk_bounding_metric) == 1.0


# =============================================================================
# Mixed config: some gamma*lamda=0, some gamma*lamda>0 with hidden layers
# =============================================================================


class TestMixedConfigRunsWithoutTrunkAssertion:
    """Mixed routing with hidden layers must not raise the trunk-trace error."""

    def test_mixed_runs_with_hidden_layers(self) -> None:
        # Two single-step demons + two temporal demons with gamma*lamda > 0.
        demons = [
            _gamma0_demon("d_short_0", 0),
            _temporal_demon("d_long_0", 1, gamma=0.9, lamda=0.5),
            _gamma0_demon("d_short_1", 2),
            _temporal_demon("d_long_1", 3, gamma=0.99, lamda=0.5),
        ]
        spec = create_horde_spec(demons)
        # Hidden layer present — would trigger trunk-trace assertion in
        # plain HordeLearner if the trunk had nonzero gamma*lamda.
        horde = MixedHorde(
            horde_spec=spec,
            hidden_sizes=(16,),
            step_size=0.05,
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        state = horde.init(5, jr.key(101))

        observations, cumulants, next_observations = _random_walk_arrays(
            num_steps=100,
            feature_dim=5,
            n_demons=4,
            seed=202,
        )

        result = run_mixed_horde_learning_loop(
            horde, state, observations, cumulants, next_observations
        )

        # All TD errors must be finite (no NaN / inf from trace coupling).
        chex.assert_tree_all_finite(result.td_errors)
        chex.assert_tree_all_finite(result.per_demon_metrics)
        chex.assert_shape(result.td_errors, (100, 4))
        chex.assert_shape(result.per_demon_metrics, (100, 4, 3))

    def test_predict_returns_finite_after_updates(self) -> None:
        demons = [
            _gamma0_demon("d0", 0),
            _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
        ]
        spec = create_horde_spec(demons)
        horde = MixedHorde(
            horde_spec=spec,
            hidden_sizes=(8,),
            step_size=0.05,
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )

        key = jr.key(303)
        state = horde.init(5, key)

        obs = jnp.ones(5)
        cumulants = jnp.array([1.0, 0.5])
        next_obs = jnp.ones(5) * 0.5

        for _ in range(20):
            result = horde.update(state, obs, cumulants, next_obs)
            state = result.state

        preds = horde.predict(state, obs)
        chex.assert_tree_all_finite(preds)
        chex.assert_shape(preds, (2,))


# =============================================================================
# Output ordering: predictions / errors come back in original demon order
# =============================================================================


class TestOriginalDemonOrder:
    """Predictions and TD targets are returned in original demon order."""

    def test_td_targets_match_per_demon_gamma(self) -> None:
        # Demons are interleaved: shared, indep, shared, indep.
        demons = [
            _gamma0_demon("d0", 0),
            _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
            _gamma0_demon("d2", 2),
            _temporal_demon("d3", 3, gamma=0.5, lamda=0.5),
        ]
        spec = create_horde_spec(demons)
        horde = MixedHorde(
            horde_spec=spec,
            hidden_sizes=(),  # linear so we can read off the math easily
            step_size=0.0,  # frozen weights
            sparsity=0.0,
        )
        key = jr.key(7)
        state = horde.init(5, key)
        obs = jnp.ones(5)
        cumulants = jnp.array([1.0, 2.0, 3.0, 4.0])
        next_obs = jnp.ones(5) * 0.5

        # Predictions before the update tell us V(s').
        v_next = horde.predict(state, next_obs)

        result = horde.update(state, obs, cumulants, next_obs)

        # gamma=0 demons: target == cumulant.
        chex.assert_trees_all_close(result.td_targets[0], cumulants[0])
        chex.assert_trees_all_close(result.td_targets[2], cumulants[2])
        # temporal demons: target == cumulant + gamma * V(s')
        chex.assert_trees_all_close(
            result.td_targets[1], cumulants[1] + 0.9 * v_next[1], atol=1e-5
        )
        chex.assert_trees_all_close(
            result.td_targets[3], cumulants[3] + 0.5 * v_next[3], atol=1e-5
        )


# =============================================================================
# Config round-trip
# =============================================================================


class TestConfigRoundtrip:
    """to_config / from_config preserves settings and produces the same network."""

    def test_config_roundtrip_mixed(self) -> None:
        demons = [
            _gamma0_demon("d0", 0),
            _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
            _gamma0_demon("d2", 2),
        ]
        spec = create_horde_spec(demons)
        original = MixedHorde(
            horde_spec=spec,
            hidden_sizes=(16, 8),
            step_size=0.5,
            sparsity=0.0,
            leaky_relu_slope=0.02,
            use_layer_norm=False,
            bounder=ObGDBounding(kappa=3.0),
        )

        config = original.to_config()
        assert config["type"] == "MixedHorde"
        assert len(config["horde_spec"]["demons"]) == 3

        restored = MixedHorde.from_config(config)

        assert restored.n_demons == 3
        assert restored.shared_indices == original.shared_indices
        assert restored.independent_indices == original.independent_indices

        # Same predictions when initialized with the same key.
        key = jr.key(42)
        s1 = original.init(5, key)
        s2 = restored.init(5, key)

        p1 = original.predict(s1, jnp.ones(5))
        p2 = restored.predict(s2, jnp.ones(5))
        chex.assert_trees_all_close(p1, p2)

    def test_config_roundtrip_all_shared(self) -> None:
        demons = [_gamma0_demon(f"d{i}", i) for i in range(3)]
        spec = create_horde_spec(demons)
        original = MixedHorde(
            horde_spec=spec,
            hidden_sizes=(8,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )

        config = original.to_config()
        restored = MixedHorde.from_config(config)
        assert restored.independent_horde is None
        assert restored.shared_horde is not None

    def test_config_roundtrip_all_independent(self) -> None:
        demons = [
            _temporal_demon(f"d{i}", i, gamma=0.9, lamda=0.5) for i in range(2)
        ]
        spec = create_horde_spec(demons)
        original = MixedHorde(
            horde_spec=spec,
            hidden_sizes=(8,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )

        config = original.to_config()
        restored = MixedHorde.from_config(config)
        assert restored.shared_horde is None
        assert restored.independent_horde is not None


class TestConfigValidation:
    """from_config rejects malformed configs with ValueError."""

    def _valid_config(self) -> dict:
        spec = create_horde_spec([_gamma0_demon("d0", 0)])
        return MixedHorde(horde_spec=spec, hidden_sizes=(4,), sparsity=0.0).to_config()

    def test_from_config_rejects_schema_and_type_mismatch(self) -> None:
        cfg = self._valid_config()
        with pytest.raises(ValueError, match="actual dict"):
            MixedHorde.from_config([("type", "MixedHorde")])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="fields"):
            MixedHorde.from_config({**cfg, "extra": 1})
        with pytest.raises(ValueError, match="fields"):
            MixedHorde.from_config(
                {key: value for key, value in cfg.items() if key != "horde_spec"}
            )
        with pytest.raises(ValueError, match="type"):
            MixedHorde.from_config({**cfg, "type": "HordeLearner"})


# =============================================================================
# Scan loop shape contract
# =============================================================================


class TestRunMixedHordeLearningLoop:
    """run_mixed_horde_learning_loop returns expected shapes."""

    def test_scan_loop_shape(self) -> None:
        n_demons = 4
        num_steps = 25
        feature_dim = 5
        demons = [
            _gamma0_demon("d0", 0),
            _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
            _gamma0_demon("d2", 2),
            _temporal_demon("d3", 3, gamma=0.5, lamda=0.5),
        ]
        spec = create_horde_spec(demons)
        horde = MixedHorde(
            horde_spec=spec,
            hidden_sizes=(8,),
            sparsity=0.0,
            bounder=ObGDBounding(kappa=2.0),
        )
        state = horde.init(feature_dim, jr.key(0))

        observations, cumulants, next_observations = _random_walk_arrays(
            num_steps=num_steps,
            feature_dim=feature_dim,
            n_demons=n_demons,
            seed=1,
        )

        result = run_mixed_horde_learning_loop(
            horde, state, observations, cumulants, next_observations
        )
        assert isinstance(result, MixedHordeLearningResult)
        chex.assert_shape(
            result.per_demon_metrics, (num_steps, n_demons, 3)
        )
        chex.assert_shape(result.td_errors, (num_steps, n_demons))

    def test_scan_loop_preserves_initialized_host_clocks(self) -> None:
        horde = MixedHorde(
            horde_spec=create_horde_spec(
                [
                    _gamma0_demon("d0", 0),
                    _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
                ]
            ),
            hidden_sizes=(4,),
            sparsity=0.0,
        )
        state = horde.init(3, jr.key(0))
        birth = 1700000000.125
        uptime = 2**24 + 0.25
        assert state.shared_state is not None
        assert state.independent_state is not None
        demon_states = tuple(
            demon.replace(birth_timestamp=birth, uptime_s=uptime)
            for demon in state.independent_state.demon_states
        )
        state = state.replace(
            birth_timestamp=birth,
            uptime_s=uptime,
            shared_state=state.shared_state.replace(
                birth_timestamp=birth,
                uptime_s=uptime,
            ),
            independent_state=state.independent_state.replace(
                birth_timestamp=birth,
                uptime_s=uptime,
                demon_states=demon_states,
            ),
        )
        observations = jnp.zeros((2, 3), dtype=jnp.float32)
        cumulants = jnp.zeros((2, 2), dtype=jnp.float32)
        result = run_mixed_horde_learning_loop(
            horde, state, observations, cumulants, observations
        )
        restored = result.state
        assert restored.shared_state is not None
        assert restored.independent_state is not None
        clocks = (
            restored,
            restored.shared_state,
            restored.independent_state,
            restored.independent_state.demon_states[0],
        )
        for clock in clocks:
            assert type(clock.birth_timestamp) is float
            assert clock.birth_timestamp == birth
            assert type(clock.uptime_s) is float
        assert restored.uptime_s > uptime
        assert restored.shared_state.uptime_s == uptime
        assert restored.independent_state.uptime_s == uptime
        assert restored.independent_state.demon_states[0].uptime_s == uptime

    @pytest.mark.parametrize("n_cumulants", [2, 4])
    def test_rejects_wrong_cumulant_width_before_routing(self, n_cumulants: int) -> None:
        # JAX clamps out-of-range indices, so a short vector would hand the
        # last demon another demon's cumulant.
        spec = create_horde_spec(
            [
                _gamma0_demon("d0", 0),
                _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
                _gamma0_demon("d2", 2),
            ]
        )
        horde = MixedHorde(horde_spec=spec, hidden_sizes=(4,), sparsity=0.0)
        state = horde.init(2, jr.key(0))
        observation = jnp.ones((2,), dtype=jnp.float32)
        cumulants = jnp.ones((n_cumulants,), dtype=jnp.float32)
        with pytest.raises(ValueError, match="cumulants must have shape"):
            horde.update(state, observation, cumulants, observation)
        with pytest.raises(ValueError, match="cumulants must have shape"):
            run_mixed_horde_learning_loop(
                horde,
                state,
                observation[None],
                cumulants[None],
                observation[None],
            )


# =============================================================================
# Step3HordeConfig dispatch
# =============================================================================


class TestStep3RoutingDispatch:
    """Step3HordeConfig.routing dispatches to the right learner class."""

    def test_shared_routing_returns_horde_learner(self) -> None:
        from alberta_framework.steps.step3 import Step3HordeConfig, make_step3_horde

        cfg = Step3HordeConfig(routing="shared")
        h = make_step3_horde(cfg)
        assert isinstance(h, HordeLearner)

    def test_independent_routing_returns_independent_demon_horde(self) -> None:
        from alberta_framework.steps.step3 import Step3HordeConfig, make_step3_horde

        cfg = Step3HordeConfig(routing="independent")
        h = make_step3_horde(cfg)
        assert isinstance(h, IndependentDemonHorde)

    def test_mixed_routing_returns_mixed_horde(self) -> None:
        from alberta_framework.steps.step3 import Step3HordeConfig, make_step3_horde

        cfg = Step3HordeConfig(routing="mixed")
        h = make_step3_horde(cfg)
        assert isinstance(h, MixedHorde)

    def test_step3_config_roundtrip_preserves_routing(self) -> None:
        from alberta_framework.steps.step3 import Step3HordeConfig

        cfg = Step3HordeConfig(routing="mixed")
        restored = Step3HordeConfig.from_dict(cfg.to_dict())
        assert restored.routing == "mixed"


def _seed_mixed_host_clocks(
    state: MixedHordeState,
    birth: float,
    uptime: float,
) -> MixedHordeState:
    """Seed Python-float lifecycle clocks on a MixedHordeState and its sub-states."""
    from typing import Any, cast

    assert state.shared_state is not None
    assert state.independent_state is not None
    demon_states = tuple(
        demon.replace(birth_timestamp=birth, uptime_s=uptime)
        for demon in state.independent_state.demon_states
    )
    return cast(
        MixedHordeState,
        cast(Any, state).replace(
            birth_timestamp=birth,
            uptime_s=uptime,
            shared_state=cast(Any, state.shared_state).replace(
                birth_timestamp=birth,
                uptime_s=uptime,
            ),
            independent_state=state.independent_state.replace(
                birth_timestamp=birth,
                uptime_s=uptime,
                demon_states=demon_states,
            ),
        ),
    )


@pytest.mark.parametrize("obs_value", [0.25, float("nan")], ids=["accepted", "rejected"])
def test_mixed_horde_update_preserves_host_clocks(obs_value: float) -> None:
    """Single-step MixedHorde.update must retain Python-float lifecycle clocks."""
    horde = MixedHorde(
        horde_spec=create_horde_spec(
            [
                _gamma0_demon("d0", 0),
                _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
            ]
        ),
        hidden_sizes=(4,),
        sparsity=0.0,
    )
    birth = 1_700_000_000.125
    uptime = float(2**24) + 0.25
    state = _seed_mixed_host_clocks(horde.init(3, jr.key(0)), birth, uptime)
    obs = jnp.full((3,), obs_value, dtype=jnp.float32)
    cumulants = jnp.array([1.0, 0.5], dtype=jnp.float32)
    next_obs = jnp.zeros((3,), dtype=jnp.float32)

    result = horde.update(state, obs, cumulants, next_obs)
    assert bool(result.update_applied) is bool(jnp.all(jnp.isfinite(obs)))
    restored = result.state
    assert restored.shared_state is not None
    assert restored.independent_state is not None
    for clock in (
        restored,
        restored.shared_state,
        restored.independent_state,
        restored.independent_state.demon_states[0],
    ):
        assert type(clock.birth_timestamp) is float
        assert type(clock.uptime_s) is float
        assert clock.birth_timestamp == birth
        assert clock.uptime_s == uptime


@pytest.mark.parametrize(
    "bad_cumulants",
    [
        jnp.array([jnp.nan, jnp.inf], dtype=jnp.float32),
        jnp.array([jnp.inf, jnp.nan], dtype=jnp.float32),
    ],
    ids=["shared_inactive_indep_inf", "shared_inf_indep_inactive"],
)
def test_mixed_horde_rejects_when_only_requested_partition_fails(
    bad_cumulants: jax.Array,
) -> None:
    """An all-NaN partition must not mask a rejected active partition."""
    horde = MixedHorde(
        horde_spec=create_horde_spec(
            [
                _gamma0_demon("d0", 0),
                _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
            ]
        ),
        hidden_sizes=(4,),
        step_size=0.05,
        sparsity=0.0,
    )
    state = horde.init(3, jr.key(17))
    obs = jnp.ones((3,), dtype=jnp.float32)
    next_obs = jnp.zeros((3,), dtype=jnp.float32)

    rejected = horde.update(state, obs, bad_cumulants, next_obs)
    assert not bool(rejected.update_applied)
    assert not bool(jnp.any(rejected.head_updates_applied))
    assert float(rejected.trunk_bounding_metric) == 0.0
    chex.assert_trees_all_equal(
        rejected.predictions, jnp.zeros((2,), dtype=jnp.float32)
    )
    chex.assert_trees_all_equal(rejected.state, state)


@pytest.mark.parametrize(
    ("cumulants", "expected_heads"),
    [
        (
            jnp.array([1.0, jnp.inf], dtype=jnp.float32),
            jnp.array([True, False], dtype=jnp.bool_),
        ),
        (
            jnp.array([jnp.inf, 1.0], dtype=jnp.float32),
            jnp.array([False, True], dtype=jnp.bool_),
        ),
    ],
    ids=["shared_commits_indep_rejects", "shared_rejects_indep_commits"],
)
def test_mixed_horde_partial_commit_when_one_active_partition_rejects(
    cumulants: jax.Array,
    expected_heads: jax.Array,
) -> None:
    """A valid active partition commits while a rejecting sibling partition stays unchanged."""
    horde = MixedHorde(
        horde_spec=create_horde_spec(
            [
                _gamma0_demon("d0", 0),
                _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
            ]
        ),
        hidden_sizes=(4,),
        step_size=0.05,
        sparsity=0.0,
    )
    state = horde.init(3, jr.key(19))
    assert state.shared_state is not None
    assert state.independent_state is not None
    obs = jnp.ones((3,), dtype=jnp.float32)
    next_obs = jnp.zeros((3,), dtype=jnp.float32)

    result = horde.update(state, obs, cumulants, next_obs)
    assert bool(result.update_applied)
    assert int(result.state.step_count) == 1
    chex.assert_trees_all_equal(result.head_updates_applied, expected_heads)
    assert result.state.shared_state is not None
    assert result.state.independent_state is not None

    if bool(expected_heads[0]):
        assert horde.shared_horde is not None
        expected_shared = horde.shared_horde.update(
            state.shared_state, obs, cumulants[:1], next_obs
        )
        assert int(result.state.shared_state.step_count) == 1
        chex.assert_trees_all_equal(
            result.state.shared_state.step_words,
            jnp.array([0, 1], dtype=jnp.uint32),
        )
        chex.assert_trees_all_close(result.state.shared_state, expected_shared.state)
        assert int(result.state.independent_state.step_count) == 0
        assert int(result.state.independent_state.demon_states[0].step_count) == 0
        chex.assert_trees_all_equal(
            result.state.independent_state, state.independent_state
        )
        assert float(result.predictions[1]) == 0.0
        assert float(result.td_errors[1]) == 0.0
        assert bool(jnp.isfinite(result.td_errors[0])) and float(result.td_errors[0]) != 0.0
    else:
        assert horde.independent_horde is not None
        expected_indep = horde.independent_horde.update(
            state.independent_state, obs, cumulants[1:], next_obs
        )
        assert int(result.state.shared_state.step_count) == 0
        chex.assert_trees_all_equal(
            result.state.shared_state.step_words,
            jnp.array([0, 0], dtype=jnp.uint32),
        )
        chex.assert_trees_all_equal(result.state.shared_state, state.shared_state)
        assert float(result.trunk_bounding_metric) == 0.0
        assert int(result.state.independent_state.step_count) == 1
        assert int(result.state.independent_state.demon_states[0].step_count) == 1
        chex.assert_trees_all_close(result.state.independent_state, expected_indep.state)
        assert float(result.predictions[0]) == 0.0
        assert float(result.td_errors[0]) == 0.0
        assert bool(jnp.isfinite(result.td_errors[1])) and float(result.td_errors[1]) != 0.0


def test_mixed_horde_loop_partial_commit_and_traced_jit_vmap() -> None:
    """Loop head_updates_applied tracks partial drops and MixedHorde.update traces cleanly."""
    horde = MixedHorde(
        horde_spec=create_horde_spec(
            [
                _gamma0_demon("d0", 0),
                _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
            ]
        ),
        hidden_sizes=(4,),
        step_size=0.05,
        sparsity=0.0,
    )
    state = _seed_mixed_host_clocks(
        horde.init(3, jr.key(29)), 1_700_000_000.125, float(2**24) + 0.25
    )
    observations = jnp.ones((2, 3), dtype=jnp.float32)
    next_observations = jnp.zeros((2, 3), dtype=jnp.float32)
    cumulants = jnp.array([[1.0, jnp.inf], [jnp.inf, 1.0]], dtype=jnp.float32)

    loop_result = run_mixed_horde_learning_loop(
        horde, state, observations, cumulants, next_observations
    )
    chex.assert_trees_all_equal(
        loop_result.updates_applied, jnp.array([True, True], dtype=jnp.bool_)
    )
    chex.assert_trees_all_equal(
        loop_result.head_updates_applied,
        jnp.array([[True, False], [False, True]], dtype=jnp.bool_),
    )
    assert int(loop_result.state.step_count) == 2
    assert loop_result.state.shared_state is not None
    assert loop_result.state.independent_state is not None
    assert int(loop_result.state.shared_state.step_count) == 1
    chex.assert_trees_all_equal(
        loop_result.state.shared_state.step_words,
        jnp.array([0, 1], dtype=jnp.uint32),
    )
    assert int(loop_result.state.independent_state.step_count) == 1

    jitted = jax.jit(horde.update)(
        state, observations[0], cumulants[0], next_observations[0]
    )
    assert bool(jitted.update_applied)
    chex.assert_trees_all_equal(
        jitted.head_updates_applied, jnp.array([True, False], dtype=jnp.bool_)
    )

    batched_cumulants = jnp.array(
        [[1.0, 0.5], [jnp.nan, jnp.inf], [1.0, jnp.inf]], dtype=jnp.float32
    )
    batched = jax.vmap(horde.update, in_axes=(None, None, 0, None))(
        state, observations[0], batched_cumulants, next_observations[0]
    )
    chex.assert_trees_all_equal(
        batched.update_applied, jnp.array([True, False, True], dtype=jnp.bool_)
    )


def test_mixed_horde_loop_finishes_device_work_before_stopping_uptime_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_mixed_horde_learning_loop must synchronize device outputs before timing."""
    from types import SimpleNamespace

    import alberta_framework.core.horde as module

    horde = MixedHorde(
        horde_spec=create_horde_spec(
            [
                _gamma0_demon("d0", 0),
                _temporal_demon("d1", 1, gamma=0.9, lamda=0.5),
            ]
        ),
        hidden_sizes=(4,),
        sparsity=0.0,
        step_size=0.05,
    )
    birth = 1_700_000_000.125
    nested_uptime = float(2**24) + 0.25
    state = _seed_mixed_host_clocks(horde.init(3, jr.key(0)), birth, nested_uptime)
    observations = jnp.full((32, 3), 0.1, dtype=jnp.float32)
    cumulants = jnp.full((32, 2), 0.2, dtype=jnp.float32)
    scan_outputs: list[object] = []
    real_scan = jax.lax.scan
    ticks = iter((100.0, 101.5))

    def recording_scan(*args: object, **kwargs: object) -> object:
        result = real_scan(*args, **kwargs)
        scan_outputs.extend(jax.tree.leaves(result))
        return result

    def clock() -> float:
        if scan_outputs:
            assert all(
                leaf.is_ready()
                for leaf in scan_outputs
                if isinstance(leaf, jax.Array)
            )
        return next(ticks)

    monkeypatch.setattr(jax.lax, "scan", recording_scan)
    monkeypatch.setattr(module, "time", SimpleNamespace(time=clock))
    result = run_mixed_horde_learning_loop(
        horde,
        state,
        observations,
        cumulants,
        observations,
    )
    assert scan_outputs
    assert int(result.state.step_count) == 32
    assert bool(jnp.all(result.updates_applied))
    assert type(result.state.uptime_s) is float
    assert result.state.uptime_s == nested_uptime + 1.5
    assert result.state.shared_state is not None
    assert result.state.independent_state is not None
    for nested in (
        result.state.shared_state,
        result.state.independent_state,
        result.state.independent_state.demon_states[0],
    ):
        assert type(nested.uptime_s) is float
        assert nested.uptime_s == nested_uptime
