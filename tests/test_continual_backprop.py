"""Tests for Continual Backprop (CBP) per-unit utility tracking + replacement.

Reference: Dohare et al. 2024, "Loss of plasticity in deep continual learning."
"""

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from alberta_framework.core.baseline_optimizers import Adam
from alberta_framework.core.continual_backprop import (
    CBPLearningResult,
    CBPMLPLearner,
    CBPMLPState,
    CBPMultiHeadMLPLearner,
    CBPMultiHeadMLPState,
    CBPUpdateResult,
    ContinualBackpropConfig,
    ContinualBackpropState,
    ContinualBackpropTracker,
    _select_replacement_index,
    _trunk_layer_activations,
    init_cbp_state,
    maybe_replace_units,
    replace_units_with_flags,
    run_cbp_learning_loop,
    update_utility,
)
from alberta_framework.core.multi_head_learner import MultiHeadMLPLearner
from alberta_framework.core.normalizers import EMANormalizer
from alberta_framework.core.optimizers import Autostep

# ======================================================================

# init_cbp_state shape / value tests
# ======================================================================



class TestInitCbpStateShapes:
    """init_cbp_state should produce zero utility/age arrays matching the trunk."""

    def test_init_cbp_state_shapes(self):
        learner = MultiHeadMLPLearner(
            n_heads=3, hidden_sizes=(32, 16), sparsity=0.0
        )
        mlp_state = learner.init(feature_dim=8, key=jr.key(0))
        cbp_state = init_cbp_state(mlp_state, (32, 16), key=jr.key(1))

        assert isinstance(cbp_state, ContinualBackpropState)
        assert len(cbp_state.utilities) == 2
        chex.assert_shape(cbp_state.utilities[0], (32,))
        chex.assert_shape(cbp_state.utilities[1], (16,))
        assert len(cbp_state.ages) == 2
        chex.assert_shape(cbp_state.ages[0], (32,))
        chex.assert_shape(cbp_state.ages[1], (16,))
        # Initial values are all zero.
        for u in cbp_state.utilities:
            chex.assert_trees_all_close(u, jnp.zeros_like(u))
        for a in cbp_state.ages:
            assert int(jnp.sum(a)) == 0

    def test_init_cbp_state_linear_baseline(self):
        learner = MultiHeadMLPLearner(
            n_heads=2, hidden_sizes=(), sparsity=0.0
        )
        mlp_state = learner.init(feature_dim=5, key=jr.key(0))
        cbp_state = init_cbp_state(mlp_state, (), key=jr.key(1))
        assert len(cbp_state.utilities) == 0
        assert len(cbp_state.ages) == 0

    def test_init_cbp_state_mismatch_raises(self):
        learner = MultiHeadMLPLearner(
            n_heads=2, hidden_sizes=(8,), sparsity=0.0
        )
        mlp_state = learner.init(feature_dim=4, key=jr.key(0))
        try:
            init_cbp_state(mlp_state, (8, 4), key=jr.key(1))
        except ValueError:
            return
        raise AssertionError("expected ValueError on mismatched hidden_sizes")

    def test_init_cbp_state_width_mismatch_raises(self):
        """The count can match while a width does not; that must not silently reshape."""
        learner = MultiHeadMLPLearner(n_heads=2, hidden_sizes=(8, 4), sparsity=0.0)
        mlp_state = learner.init(feature_dim=4, key=jr.key(0))
        with pytest.raises(
            ValueError,
            match=r"^hidden_sizes\[1\]=1 does not match trunk layer 1 width \(4\)$",
        ):
            init_cbp_state(mlp_state, (8, 1), key=jr.key(1))
        with pytest.raises(ValueError, match=r"^hidden_sizes\[0\]=1 does not match"):
            init_cbp_state(mlp_state, (1, 4), key=jr.key(1))

    def test_wrapper_reuses_canonical_multi_head_dimensions(self):
        learner = CBPMultiHeadMLPLearner(
            n_heads=np.int32(2),  # type: ignore[arg-type]
            hidden_sizes=(np.uint16(3),),  # type: ignore[arg-type]
        )
        assert type(learner.n_heads) is int
        assert learner.n_heads == 2
        assert learner.hidden_sizes == (3,)
        assert type(learner.hidden_sizes[0]) is int

    def test_wrapper_delegates_direct_tuple_and_feature_dimension_validation(self):
        with pytest.raises(ValueError, match="hidden_sizes.*tuple"):
            CBPMultiHeadMLPLearner(n_heads=1, hidden_sizes=[2])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="per_head_gamma_lamda.*tuple"):
            CBPMultiHeadMLPLearner(
                n_heads=1,
                hidden_sizes=(),
                per_head_gamma_lamda=[0.5],  # type: ignore[arg-type]
            )

        learner = CBPMultiHeadMLPLearner(n_heads=1, hidden_sizes=())
        with pytest.raises(ValueError, match="feature_dim"):
            learner.init(True, jr.key(0))  # type: ignore[arg-type]

    def test_wrapper_from_config_requires_json_lists(self):
        learner = CBPMultiHeadMLPLearner(
            n_heads=1,
            hidden_sizes=(),
            per_head_gamma_lamda=(0.5,),
        )
        hidden_tuple = learner.to_config()
        hidden_tuple["hidden_sizes"] = ()
        with pytest.raises(ValueError, match="hidden_sizes.*list"):
            CBPMultiHeadMLPLearner.from_config(hidden_tuple)

        per_head_tuple = learner.to_config()
        per_head_tuple["per_head_gamma_lamda"] = (0.5,)
        with pytest.raises(ValueError, match="per_head_gamma_lamda.*list"):
            CBPMultiHeadMLPLearner.from_config(per_head_tuple)

    def test_wrapper_from_config_requires_exact_outer_schema(self):
        config = CBPMultiHeadMLPLearner(n_heads=1, hidden_sizes=()).to_config()
        for field, value in (
            ("type", "WrongLearner"),
            ("state_schema", "wrong-schema"),
        ):
            invalid = dict(config)
            invalid[field] = value
            with pytest.raises(ValueError):
                CBPMultiHeadMLPLearner.from_config(invalid)

        missing = dict(config)
        missing.pop("optimizer")
        with pytest.raises(ValueError, match="fields"):
            CBPMultiHeadMLPLearner.from_config(missing)
        unknown = dict(config)
        unknown["unknown"] = 1
        with pytest.raises(ValueError, match="fields"):
            CBPMultiHeadMLPLearner.from_config(unknown)


# ======================================================================

# Utility update behaviour
# ======================================================================



class TestReplacedUnitAdamStepCount:
    """A replaced unit restarts Adam's bias correction with its moments."""

    STEP_SIZE = 1e-3

    def test_first_step_after_replacement_is_adams_nominal_step(self) -> None:
        learner = CBPMultiHeadMLPLearner(
            n_heads=1,
            hidden_sizes=(8,),
            optimizer=Adam(self.STEP_SIZE, 0.9, 0.999, 1e-8),
            cbp_config=ContinualBackpropConfig(replacement_rate=1 / 8, maturity_threshold=50),
            use_layer_norm=False,
        )
        state = learner.init(feature_dim=4, key=jr.key(0))
        rng = np.random.default_rng(0)

        def sample() -> tuple[jax.Array, jax.Array]:
            x = jnp.asarray(rng.normal(size=4), dtype=jnp.float32)
            return x, jnp.asarray([float(np.sin(x[0]))], dtype=jnp.float32)

        for _ in range(200):
            result = learner.update(state, *sample())
            state = result.state
            if bool(result.replacements_made[0]):
                break
        assert bool(result.replacements_made[0])
        unit = int(jnp.argmin(state.cbp_state.ages[0]))
        assert int(state.cbp_state.ages[0][unit]) == 0
        head_opt = state.mlp_state.head_optimizer_states[0][0]
        assert float(head_opt.m[0, unit]) == 0.0
        assert float(head_opt.t[0, unit]) == 0.0
        assert float(jnp.max(head_opt.t)) == 50.0

        before = float(state.mlp_state.head_params.weights[0][0, unit])
        for _ in range(20):
            result = learner.update(state, *sample())
            after = float(result.state.mlp_state.head_params.weights[0][0, unit])
            if after != before:
                break
            state = result.state
        assert after != before
        # Fresh zero moments with a reset count give Adam's nominal first step.
        assert abs(after - before) == pytest.approx(self.STEP_SIZE, rel=1e-3)


class TestUtilityUpdate:
    """Utility EMA should respond to active vs inactive units."""

    def test_utility_increases_with_active_unit(self):
        """After repeated nonzero (act, grad), the utility EMA must rise."""
        # Two-layer trunk so we can target the second layer with known
        # activations and gradients.
        layer_size = 4
        cbp_state = ContinualBackpropState(  # type: ignore[call-arg]
            utilities=(jnp.zeros(layer_size, dtype=jnp.float32),),
            ages=(jnp.zeros(layer_size, dtype=jnp.int32),),
            replacement_accumulators=jnp.zeros(1, dtype=jnp.float32),
            rng_key=jr.key(0),
        )
        # Activation = 1 everywhere, gradient = [1, 0, 1, 0].
        activations = (jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float32),)
        grads = (jnp.array([1.0, 0.0, 1.0, 0.0], dtype=jnp.float32),)

        # Run many EMA updates.
        decay = 0.9
        state = cbp_state
        for _ in range(100):
            state = update_utility(state, activations, grads, decay)

        u_final = state.utilities[0]
        # Active units (0, 2) should have a much larger utility than
        # inactive units (1, 3).
        assert float(u_final[0]) > float(u_final[1])
        assert float(u_final[2]) > float(u_final[3])
        # Inactive should still be ~0.
        assert float(u_final[1]) < 1e-6
        assert float(u_final[3]) < 1e-6
        # Active should have approached 1.0 from below.
        assert 0.0 < float(u_final[0]) < 1.0

    def test_age_increments_each_call(self):
        cbp_state = ContinualBackpropState(  # type: ignore[call-arg]
            utilities=(jnp.zeros(3, dtype=jnp.float32),),
            ages=(jnp.zeros(3, dtype=jnp.int32),),
            replacement_accumulators=jnp.zeros(1, dtype=jnp.float32),
            rng_key=jr.key(0),
        )
        acts = (jnp.zeros(3, dtype=jnp.float32),)
        grads = (jnp.zeros(3, dtype=jnp.float32),)
        state = cbp_state
        for _ in range(10):
            state = update_utility(state, acts, grads, 0.99)
        assert int(state.ages[0][0]) == 10
        assert int(state.ages[0][1]) == 10
        assert int(state.ages[0][2]) == 10

    def test_age_saturates_at_int32_max_without_losing_maturity(self) -> None:
        """int32 ages must not wrap; wraparound makes mature units ineligible."""
        int32_max = np.iinfo(np.int32).max
        wrapped = jnp.array(int32_max, dtype=jnp.int32) + jnp.array(1, dtype=jnp.int32)
        assert int(wrapped) == -int32_max - 1

        cbp_state = ContinualBackpropState(  # type: ignore[call-arg]
            utilities=(jnp.array([0.9, 0.1], dtype=jnp.float32),),
            ages=(jnp.array([int32_max, int32_max], dtype=jnp.int32),),
            replacement_accumulators=jnp.zeros(1, dtype=jnp.float32),
            rng_key=jr.key(0),
        )
        acts = (jnp.array([1.0, 1.0], dtype=jnp.float32),)
        grads = (jnp.array([0.1, 0.1], dtype=jnp.float32),)
        new = update_utility(cbp_state, acts, grads, 0.9)
        assert int(new.ages[0][0]) == int32_max
        assert int(new.ages[0][1]) == int32_max
        idx, has = _select_replacement_index(new.utilities[0], new.ages[0], 10, 0.9)
        assert bool(has)
        assert int(idx) == 1

    def test_inf_activation_silent_grad_holds_finite_utility(self) -> None:
        """Inf activation * a silent gradient is 0*inf = NaN utility.

        Fail-closed: keep the previous finite EMA for that unit so
        replacement does not treat NaN as the lowest-utility mature unit.
        """
        cbp_state = ContinualBackpropState(  # type: ignore[call-arg]
            utilities=(jnp.array([0.9, 0.1], dtype=jnp.float32),),
            ages=(jnp.array([100, 100], dtype=jnp.int32),),
            replacement_accumulators=jnp.zeros(1, dtype=jnp.float32),
            rng_key=jr.key(0),
        )
        activations = (jnp.array([jnp.inf, 1.0], dtype=jnp.float32),)
        grads = (jnp.array([0.0, 0.2], dtype=jnp.float32),)
        new = update_utility(cbp_state, activations, grads, 0.9)
        assert bool(jnp.all(jnp.isfinite(new.utilities[0])))
        chex.assert_trees_all_close(new.utilities[0][0], cbp_state.utilities[0][0])
        idx, has = _select_replacement_index(new.utilities[0], new.ages[0], 10, 0.9)
        assert bool(has)
        assert int(idx) == 1

    def test_zero_decay_does_not_multiply_inf_utility(self) -> None:
        """decay=0 times an infinite utility EMA is NaN and would be committed."""
        cbp_state = ContinualBackpropState(  # type: ignore[call-arg]
            utilities=(jnp.array([jnp.inf, jnp.inf], dtype=jnp.float32),),
            ages=(jnp.array([5, 5], dtype=jnp.int32),),
            replacement_accumulators=jnp.zeros(1, dtype=jnp.float32),
            rng_key=jr.key(0),
        )
        activations = (jnp.array([1.0, 0.5], dtype=jnp.float32),)
        grads = (jnp.array([0.2, -0.4], dtype=jnp.float32),)
        raw = jnp.asarray(0.0, dtype=jnp.float32) * jnp.asarray(jnp.inf, dtype=jnp.float32)
        assert not bool(jnp.isfinite(raw))

        new = update_utility(cbp_state, activations, grads, 0.0)
        assert bool(jnp.all(jnp.isfinite(new.utilities[0])))
        expected = jnp.abs(activations[0] * grads[0])
        chex.assert_trees_all_close(new.utilities[0], expected)

    @pytest.mark.parametrize(
        "decay",
        [1.0, 1.5, -0.5, float("nan"), float("inf"), 1.0 - 1e-9, 1e-50],
    )
    def test_update_utility_rejects_decay_outside_half_open_unit_interval(
        self, decay: float
    ) -> None:
        """The documented ``[0, 1)`` decay domain must be enforced directly.

        ``ContinualBackpropConfig`` already rejects these values, but the
        public ``update_utility`` accepted them: decay 1 (or a value just
        below 1 that narrows to float32 1.0) froze the EMA while ages kept
        incrementing, decay above 1 amplified utilities, a negative decay
        oscillated them, and NaN/inf poisoned every utility.
        """
        cbp_state = ContinualBackpropState(  # type: ignore[call-arg]
            utilities=(jnp.full(4, 0.5, dtype=jnp.float32),),
            ages=(jnp.zeros(4, dtype=jnp.int32),),
            replacement_accumulators=jnp.zeros(1, dtype=jnp.float32),
            rng_key=jr.key(0),
        )
        acts = (jnp.ones(4, dtype=jnp.float32),)
        grads = (jnp.ones(4, dtype=jnp.float32),)
        with pytest.raises(ValueError, match="decay_rate"):
            update_utility(cbp_state, acts, grads, decay)

    @pytest.mark.parametrize(
        ("act_shape", "grad_shape"),
        [((4, 1), (4,)), ((1,), (1,)), ((1, 4), (4,)), ((4,), (4, 1))],
    )
    def test_update_utility_rejects_broadcasting_layer_shapes(
        self, act_shape: tuple[int, ...], grad_shape: tuple[int, ...]
    ) -> None:
        """Per-layer inputs must match the utility shape exactly.

        Broadcasting silently rewrote the state shape (e.g. a ``(4, 1)``
        activation against ``(4,)`` utilities produced ``(4, 4)``
        utilities) or credited one unit's contribution to every unit.
        """
        cbp_state = ContinualBackpropState(  # type: ignore[call-arg]
            utilities=(jnp.full(4, 0.5, dtype=jnp.float32),),
            ages=(jnp.zeros(4, dtype=jnp.int32),),
            replacement_accumulators=jnp.zeros(1, dtype=jnp.float32),
            rng_key=jr.key(0),
        )
        acts = (jnp.ones(act_shape, dtype=jnp.float32),)
        grads = (jnp.ones(grad_shape, dtype=jnp.float32),)
        with pytest.raises(ValueError, match="shape"):
            update_utility(cbp_state, acts, grads, 0.9)


class TestWrapperUtilityGradients:
    """The CBP wrapper should track utility in every hidden layer."""

    def test_multilayer_update_assigns_utility_to_earlier_layers(self):
        learner = CBPMultiHeadMLPLearner(
            n_heads=1,
            hidden_sizes=(6, 5),
            cbp_config=ContinualBackpropConfig(
                decay_rate=0.0,
                replacement_rate=0.0,
                maturity_threshold=1000,
                enabled=True,
            ),
            step_size=0.01,
            sparsity=0.0,
            use_layer_norm=False,
        )
        state = learner.init(feature_dim=4, key=jr.key(123))
        obs = jnp.array([0.4, -0.2, 0.7, 1.0], dtype=jnp.float32)
        targets = jnp.array([1.5], dtype=jnp.float32)

        result = learner.update(state, obs, targets)

        first_layer_utility = float(jnp.sum(result.state.cbp_state.utilities[0]))
        second_layer_utility = float(jnp.sum(result.state.cbp_state.utilities[1]))
        assert first_layer_utility > 1e-8
        assert second_layer_utility > 1e-8


# ======================================================================

# Replacement re-initializes low-utility units
# ======================================================================



class TestReplacement:
    """maybe_replace_units must re-init low-utility units beyond maturity."""

    def test_replacement_re_initializes_low_utility_unit(self):
        """Force a replacement and verify the unit's incoming weights changed."""
        learner = MultiHeadMLPLearner(
            n_heads=1, hidden_sizes=(4,), sparsity=0.0
        )
        mlp_state = learner.init(feature_dim=3, key=jr.key(42))
        cbp_state = init_cbp_state(mlp_state, (4,), key=jr.key(7))

        # Set utilities so unit 2 has the lowest, age above maturity.
        utilities = (jnp.array([5.0, 5.0, 0.001, 5.0], dtype=jnp.float32),)
        ages = (jnp.array([200, 200, 200, 200], dtype=jnp.int32),)
        # Force the replacement accumulator high enough to fire this step.
        accum = jnp.array([1.0], dtype=jnp.float32)
        cbp_state = cbp_state.replace(  # type: ignore[attr-defined]
            utilities=utilities, ages=ages, replacement_accumulators=accum
        )

        config = ContinualBackpropConfig(
            decay_rate=0.99,
            replacement_rate=1.0,  # large -> guaranteed to fire
            maturity_threshold=100,
            enabled=True,
        )

        old_row_2 = mlp_state.trunk_params.weights[0][2].copy()
        new_mlp_state, new_cbp_state = maybe_replace_units(
            mlp_state, cbp_state, config, sparsity=0.0
        )
        new_row_2 = new_mlp_state.trunk_params.weights[0][2]
        # The chosen unit's row should differ from before (with sparsity=0
        # the new row is dense, drawn from sparse_init).
        assert not jnp.allclose(old_row_2, new_row_2), (
            "replaced unit's incoming weights should change"
        )
        # Other rows must NOT change.
        chex.assert_trees_all_close(
            mlp_state.trunk_params.weights[0][0],
            new_mlp_state.trunk_params.weights[0][0],
        )
        chex.assert_trees_all_close(
            mlp_state.trunk_params.weights[0][1],
            new_mlp_state.trunk_params.weights[0][1],
        )
        chex.assert_trees_all_close(
            mlp_state.trunk_params.weights[0][3],
            new_mlp_state.trunk_params.weights[0][3],
        )
        # Outgoing column 2 in the head weight matrix should be zero.
        head_w = new_mlp_state.head_params.weights[0]
        chex.assert_trees_all_close(
            head_w[:, 2], jnp.zeros_like(head_w[:, 2])
        )

    def test_age_resets_on_replacement(self):
        learner = MultiHeadMLPLearner(
            n_heads=1, hidden_sizes=(4,), sparsity=0.0
        )
        mlp_state = learner.init(feature_dim=3, key=jr.key(42))
        cbp_state = init_cbp_state(mlp_state, (4,), key=jr.key(7))

        utilities = (jnp.array([5.0, 5.0, 0.001, 5.0], dtype=jnp.float32),)
        ages = (jnp.array([200, 200, 200, 200], dtype=jnp.int32),)
        cbp_state = cbp_state.replace(  # type: ignore[attr-defined]
            utilities=utilities,
            ages=ages,
            replacement_accumulators=jnp.array([1.0], dtype=jnp.float32),
        )
        config = ContinualBackpropConfig(
            decay_rate=0.99,
            replacement_rate=1.0,
            maturity_threshold=100,
            enabled=True,
        )
        _, new_cbp = maybe_replace_units(
            mlp_state, cbp_state, config, sparsity=0.0
        )
        # Unit 2 had lowest utility, so its age should be reset to 0.
        assert int(new_cbp.ages[0][2]) == 0
        # Other units retain their age.
        assert int(new_cbp.ages[0][0]) == 200
        assert int(new_cbp.ages[0][1]) == 200
        assert int(new_cbp.ages[0][3]) == 200
        # Utility of replaced unit should be reset to 0.
        assert float(new_cbp.utilities[0][2]) == 0.0

    def test_maturity_threshold_protects_young_units(self):
        """No unit above maturity_threshold => no replacement happens."""
        learner = MultiHeadMLPLearner(
            n_heads=1, hidden_sizes=(4,), sparsity=0.0
        )
        mlp_state = learner.init(feature_dim=3, key=jr.key(42))
        cbp_state = init_cbp_state(mlp_state, (4,), key=jr.key(7))

        # Even though utility is very low, every unit's age is below
        # maturity threshold.
        utilities = (jnp.array([0.001, 0.001, 0.001, 0.001], dtype=jnp.float32),)
        ages = (jnp.array([5, 5, 5, 5], dtype=jnp.int32),)
        cbp_state = cbp_state.replace(  # type: ignore[attr-defined]
            utilities=utilities,
            ages=ages,
            replacement_accumulators=jnp.array([1.0], dtype=jnp.float32),
        )
        config = ContinualBackpropConfig(
            decay_rate=0.99,
            replacement_rate=1.0,
            maturity_threshold=100,
            enabled=True,
        )

        new_mlp_state, new_cbp = maybe_replace_units(
            mlp_state, cbp_state, config, sparsity=0.0
        )
        # All weights must be unchanged.
        chex.assert_trees_all_close(
            mlp_state.trunk_params.weights[0],
            new_mlp_state.trunk_params.weights[0],
        )
        # Ages and utilities must be unchanged.
        chex.assert_trees_all_close(cbp_state.ages[0], new_cbp.ages[0])
        chex.assert_trees_all_close(
            cbp_state.utilities[0], new_cbp.utilities[0]
        )


    def _replacement_trace(
        self, *, n_units: int, rate: float, maturity: int, steps: int
    ) -> tuple[list[int], float]:
        """Drive maybe_replace_units with ages advancing one per step; count replacements."""
        learner = MultiHeadMLPLearner(n_heads=1, hidden_sizes=(n_units,), sparsity=0.0)
        mlp_state = learner.init(feature_dim=3, key=jr.key(1))
        cbp_state = init_cbp_state(mlp_state, (n_units,), key=jr.key(2))
        config = ContinualBackpropConfig(
            decay_rate=0.99, replacement_rate=rate, maturity_threshold=maturity, enabled=True
        )
        replaced_per_step: list[int] = []
        for step in range(steps):
            cbp_state = cbp_state.replace(  # type: ignore[attr-defined]
                ages=(jnp.full((n_units,), step, dtype=jnp.int32),),
                utilities=(jnp.linspace(0.001, 1.0, n_units, dtype=jnp.float32),),
            )
            mlp_state, cbp_state, replaced = replace_units_with_flags(
                mlp_state, cbp_state, config, sparsity=0.0
            )
            replaced_per_step.append(int(bool(replaced[0])))
        return replaced_per_step, float(cbp_state.replacement_accumulators[0])

    def test_replacement_budget_does_not_accrue_while_every_unit_is_immature(self):
        """No warm-up debt: rate 1e-3 on 32 units is ~1 per 31 steps, not 32 in a row."""
        replaced, _ = self._replacement_trace(n_units=32, rate=1e-3, maturity=1000, steps=1100)
        assert sum(replaced[:1000]) == 0
        burst = sum(replaced[1000:1040])
        assert burst <= 2, f"warm-up debt discharged as a burst of {burst} replacements"
        assert 1 <= sum(replaced) <= 4

    def test_replacement_budget_never_carries_more_than_one_pending_unit(self):
        """rate * n_units > 1 saturates at one replacement per step without unbounded debt."""
        replaced, final_accumulator = self._replacement_trace(
            n_units=8, rate=0.5, maturity=0, steps=20
        )
        assert sum(replaced) == 20
        assert final_accumulator <= 1.0


    def test_wrapper_replacements_made_is_the_gated_decision(self):
        """replacements_made must not be re-inferred from the old rate * hidden_size formula."""
        learner = CBPMultiHeadMLPLearner(
            n_heads=1,
            hidden_sizes=(32,),
            cbp_config=ContinualBackpropConfig(
                decay_rate=0.99, replacement_rate=0.02, maturity_threshold=1000, enabled=True
            ),
            step_size=0.01,
            sparsity=0.0,
            use_layer_norm=False,
        )
        state = learner.init(feature_dim=4, key=jr.key(9))
        obs = jnp.array([0.4, -0.2, 0.7, 1.0], dtype=jnp.float32)
        result = learner.update(state, obs, jnp.array([1.5], dtype=jnp.float32))
        assert int(jnp.max(result.state.cbp_state.ages[0])) == 1
        assert float(result.state.cbp_state.replacement_accumulators[0]) == 0.0
        assert not bool(result.replacements_made[0])

        matured = result.state.replace(  # type: ignore[attr-defined]
            cbp_state=result.state.cbp_state.replace(  # type: ignore[attr-defined]
                ages=(jnp.full((32,), 5000, dtype=jnp.int32),),
                replacement_accumulators=jnp.array([0.9], dtype=jnp.float32),
            )
        )
        weights_before = matured.mlp_state.trunk_params.weights[0]
        fired = learner.update(matured, obs, jnp.array([1.5], dtype=jnp.float32))
        assert bool(fired.replacements_made[0])
        changed_rows = jnp.any(
            fired.state.mlp_state.trunk_params.weights[0] != weights_before, axis=1
        )
        assert int(jnp.sum(fired.state.cbp_state.ages[0] == 0)) == 1
        assert int(jnp.sum(changed_rows)) >= 1


# ======================================================================

# enabled=False returns unchanged state
# ======================================================================



class TestDisabledReturnsUnchanged:
    """With enabled=False, the wrapper must match plain MultiHeadMLPLearner."""

    def test_disabled_matches_base_learner(self):
        feature_dim = 5
        n_heads = 2
        cbp_config = ContinualBackpropConfig(enabled=False)
        cbp_learner = CBPMultiHeadMLPLearner(
            n_heads=n_heads,
            hidden_sizes=(8,),
            cbp_config=cbp_config,
            step_size=0.1,
            sparsity=0.0,
        )
        plain_learner = MultiHeadMLPLearner(
            n_heads=n_heads,
            hidden_sizes=(8,),
            step_size=0.1,
            sparsity=0.0,
        )
        # Same key feeds both: cbp_learner.init splits the key internally
        # so the underlying MLP gets the first split. Match it manually.
        key = jr.key(2024)
        mlp_key, _cbp_key = jr.split(key)

        cbp_state = cbp_learner.init(feature_dim, key)
        plain_state = plain_learner.init(feature_dim, mlp_key)

        # Sanity: same starting weights.
        chex.assert_trees_all_close(
            cbp_state.mlp_state.trunk_params.weights[0],
            plain_state.trunk_params.weights[0],
        )

        # Run a few updates on identical data.
        observations = jr.normal(jr.key(11), (10, feature_dim))
        targets = jr.normal(jr.key(12), (10, n_heads))

        cbp_running = cbp_state
        plain_running = plain_state
        for i in range(observations.shape[0]):
            obs = observations[i]
            tgt = targets[i]
            cbp_result = cbp_learner.update(cbp_running, obs, tgt)
            plain_result = plain_learner.update(plain_running, obs, tgt)

            # Predictions and trunk weights should match exactly.
            chex.assert_trees_all_close(
                cbp_result.predictions, plain_result.predictions, atol=1e-6
            )
            chex.assert_trees_all_close(
                cbp_result.state.mlp_state.trunk_params.weights[0],
                plain_result.state.trunk_params.weights[0],
                atol=1e-6,
            )

            cbp_running = cbp_result.state
            plain_running = plain_result.state


# ======================================================================

# JIT compatibility
# ======================================================================



class TestJitCompatibility:
    """Utility update should JIT-compile and produce identical results."""

    def test_jit_compatibility(self):
        """jit(update_utility) matches eager update_utility output."""
        cbp_state = ContinualBackpropState(  # type: ignore[call-arg]
            utilities=(jnp.zeros(4, dtype=jnp.float32),),
            ages=(jnp.zeros(4, dtype=jnp.int32),),
            replacement_accumulators=jnp.zeros(1, dtype=jnp.float32),
            rng_key=jr.key(0),
        )
        acts = (jnp.array([1.0, 0.5, -0.2, 0.0], dtype=jnp.float32),)
        grads = (jnp.array([0.1, 0.4, -0.3, 0.2], dtype=jnp.float32),)
        decay = 0.9

        # Eager version.
        eager_out = update_utility(cbp_state, acts, grads, decay)

        # JITted version (decay must be a JAX scalar so we close over it).
        @jax.jit
        def step(s, a, g):
            return update_utility(s, a, g, decay)

        jit_out = step(cbp_state, acts, grads)

        chex.assert_trees_all_close(
            eager_out.utilities[0], jit_out.utilities[0]
        )
        chex.assert_trees_all_close(eager_out.ages[0], jit_out.ages[0])

    def test_full_update_jit_compatible(self):
        """The full CBPMultiHeadMLPLearner.update is JIT-compiled & runs."""
        learner = CBPMultiHeadMLPLearner(
            n_heads=2,
            hidden_sizes=(8,),
            cbp_config=ContinualBackpropConfig(
                decay_rate=0.99,
                replacement_rate=0.05,
                maturity_threshold=10,
            ),
            step_size=0.05,
            sparsity=0.0,
        )
        state = learner.init(feature_dim=4, key=jr.key(0))
        obs = jr.normal(jr.key(1), (4,))
        targets = jnp.array([0.5, -0.3])
        # Multiple update calls reuse the cached compilation.
        for _ in range(5):
            result = learner.update(state, obs, targets)
            chex.assert_tree_all_finite(result.predictions)
            chex.assert_tree_all_finite(result.errors)
            state = result.state


# ======================================================================

# Wrapper plumbing: shapes, init split, predict path
# ======================================================================



class TestWrapperPlumbing:
    """CBPMultiHeadMLPLearner constructor + init/predict basics."""

    def test_init_returns_joint_state(self):
        learner = CBPMultiHeadMLPLearner(
            n_heads=2,
            hidden_sizes=(16, 8),
            cbp_config=ContinualBackpropConfig(),
            sparsity=0.0,
        )
        state = learner.init(feature_dim=5, key=jr.key(0))
        assert isinstance(state, CBPMultiHeadMLPState)
        # Trunk shapes match.
        chex.assert_shape(state.mlp_state.trunk_params.weights[0], (16, 5))
        chex.assert_shape(state.mlp_state.trunk_params.weights[1], (8, 16))
        # CBP shapes match.
        chex.assert_shape(state.cbp_state.utilities[0], (16,))
        chex.assert_shape(state.cbp_state.utilities[1], (8,))

    def test_predict_shape(self):
        learner = CBPMultiHeadMLPLearner(
            n_heads=4,
            hidden_sizes=(8,),
            cbp_config=ContinualBackpropConfig(),
            sparsity=0.0,
        )
        state = learner.init(feature_dim=3, key=jr.key(0))
        preds = learner.predict(state, jnp.array([0.1, -0.2, 0.5]))
        chex.assert_shape(preds, (4,))
        chex.assert_tree_all_finite(preds)


@pytest.mark.parametrize("disable_jit", [True, False])
@pytest.mark.parametrize("rejection", ["overflow", "nonfinite_target", "exhausted_counter"])
@pytest.mark.parametrize("interface", ["multi", "single", "scan"])
def test_cbp_rejected_update_preserves_learned_state(
    disable_jit: bool, rejection: str, interface: str
) -> None:
    learner = CBPMultiHeadMLPLearner(
        n_heads=1,
        hidden_sizes=(2,),
        optimizer=Adam(step_size=0.01),
        sparsity=0.0,
        use_layer_norm=False,
        cbp_config=ContinualBackpropConfig(
            replacement_rate=1.0, maturity_threshold=3
        ),
    )
    observation = jnp.array([0.1, 0.2], dtype=jnp.float32)
    targets = jnp.array([1.0], dtype=jnp.float32)
    with jax.disable_jit(disable_jit):
        state = learner.init(2, jr.key(0, impl="threefry2x32"))
        state = state.replace(
            mlp_state=state.mlp_state.replace(birth_timestamp=0.0, uptime_s=0.0)
        )
        for _ in range(2):
            state = learner.update(state, observation, targets).state
        np.testing.assert_array_equal(state.cbp_state.ages[0], [2, 2])
        accepted = learner.update(state, observation, targets)
        assert bool(jnp.any(accepted.replacements_made))

        if rejection == "overflow":
            targets = jnp.array([1e30], dtype=jnp.float32)
        elif rejection == "nonfinite_target":
            targets = jnp.array([jnp.inf], dtype=jnp.float32)
        else:
            state = state.replace(
                mlp_state=state.mlp_state.replace(
                    step_count=jnp.asarray(2**31 - 1, dtype=jnp.int32),
                    step_words=jnp.full((2,), 2**32 - 1, dtype=jnp.uint32),
                )
            )
        base = learner.learner.update(state.mlp_state, observation, targets)
        assert not bool(base.update_applied)
        chex.assert_trees_all_equal(base.state, state.mlp_state)

        if interface == "scan":
            result = run_cbp_learning_loop(
                learner, state, observation[None, :], targets[None, :]
            )
            actual = result.state
        elif interface == "single":
            adapter = CBPMLPLearner.from_config(
                {
                    key: value
                    for key, value in learner.to_config().items()
                    if key not in {"n_heads", "per_head_gamma_lamda"}
                }
                | {"type": "CBPMLPLearner"}
            )
            result = adapter.update(CBPMLPState(multi_state=state), observation, targets[0])
            actual = result.state.multi_state
        else:
            result = learner.update(state, observation, targets)
            actual = result.state

        assert not bool(jnp.any(result.replacements_made))
        chex.assert_trees_all_equal(
            actual.mlp_state.replace(uptime_s=state.mlp_state.uptime_s),
            state.mlp_state,
        )
        chex.assert_trees_all_equal(
            actual.cbp_state.replace(rng_key=jr.key_data(actual.cbp_state.rng_key)),
            state.cbp_state.replace(rng_key=jr.key_data(state.cbp_state.rng_key)),
        )


class TestSingleOutputCBPMLP:
    """Single-output CBP MLP adapter should behave like a scalar learner."""

    def test_update_returns_scalar_prediction_and_error(self):
        learner = CBPMLPLearner(
            hidden_sizes=(8,),
            cbp_config=ContinualBackpropConfig(
                decay_rate=0.99,
                replacement_rate=0.0,
                maturity_threshold=100,
            ),
            step_size=0.05,
            sparsity=0.0,
        )
        state = learner.init(feature_dim=4, key=jr.key(13))
        assert isinstance(state, CBPMLPState)

        result = learner.update(
            state,
            jnp.array([0.2, -0.1, 0.4, 0.7], dtype=jnp.float32),
            jnp.array(1.0, dtype=jnp.float32),
        )

        chex.assert_shape(result.prediction, ())
        chex.assert_shape(result.error, ())
        chex.assert_shape(result.metrics, (3,))
        chex.assert_shape(result.replacements_made, (1,))
        chex.assert_tree_all_finite(result.metrics)

    def test_config_roundtrip(self):
        learner = CBPMLPLearner(
            hidden_sizes=(16, 8),
            cbp_config=ContinualBackpropConfig(
                decay_rate=0.97,
                replacement_rate=2e-4,
                maturity_threshold=200,
            ),
            step_size=0.05,
            sparsity=0.5,
            utility_decay=0.95,
        )

        rebuilt = CBPMLPLearner.from_config(learner.to_config())

        assert rebuilt.to_config() == learner.to_config()


# ======================================================================

# Full loop smoke test
# ======================================================================



class TestLoop:
    """run_cbp_learning_loop should run end-to-end."""

    def test_run_cbp_learning_loop_smoke(self):
        learner = CBPMultiHeadMLPLearner(
            n_heads=1,
            hidden_sizes=(8,),
            cbp_config=ContinualBackpropConfig(
                decay_rate=0.99,
                replacement_rate=0.01,
                maturity_threshold=20,
                enabled=True,
            ),
            step_size=0.05,
            sparsity=0.0,
        )
        state = learner.init(feature_dim=4, key=jr.key(0))
        observations = jr.normal(jr.key(1), (50, 4))
        targets = jr.normal(jr.key(2), (50, 1))

        result = run_cbp_learning_loop(learner, state, observations, targets)
        assert isinstance(result, CBPLearningResult)
        chex.assert_shape(result.per_head_metrics, (50, 1, 3))
        chex.assert_shape(result.replacements_made, (50, 1))

    def test_learning_loop_preserves_initialized_host_clocks(self):
        learner = CBPMultiHeadMLPLearner(
            n_heads=1,
            hidden_sizes=(4,),
            cbp_config=ContinualBackpropConfig(enabled=False),
            step_size=0.05,
            sparsity=0.0,
        )
        state = learner.init(feature_dim=2, key=jr.key(0))
        birth = 1700000000.125
        uptime = 2**24 + 0.25
        state = state.replace(
            mlp_state=state.mlp_state.replace(
                birth_timestamp=birth,
                uptime_s=uptime,
            )
        )
        observations = jnp.zeros((2, 2), dtype=jnp.float32)
        targets = jnp.zeros((2, 1), dtype=jnp.float32)

        result = run_cbp_learning_loop(learner, state, observations, targets)
        clocks = result.state.mlp_state

        assert type(clocks.birth_timestamp) is float
        assert clocks.birth_timestamp == birth
        assert type(clocks.uptime_s) is float
        assert clocks.uptime_s > uptime
        chex.assert_tree_all_finite(result.per_head_metrics)

    def test_learning_loop_finishes_device_work_before_stopping_uptime_clock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reported uptime must cover scan completion, not only dispatch."""
        from types import SimpleNamespace

        import alberta_framework.core.continual_backprop as module

        learner = CBPMultiHeadMLPLearner(
            n_heads=1,
            hidden_sizes=(4,),
            cbp_config=ContinualBackpropConfig(enabled=False),
            step_size=0.05,
            sparsity=0.0,
        )
        state = learner.init(feature_dim=2, key=jr.key(0))
        observations = jnp.zeros((2, 2), dtype=jnp.float32)
        targets = jnp.zeros((2, 1), dtype=jnp.float32)
        real_scan = jax.lax.scan
        scan_returned = False
        blocked: list[object] = []

        def recording_scan(*args: object, **kwargs: object) -> object:
            nonlocal scan_returned
            result = real_scan(*args, **kwargs)
            scan_returned = True
            return result

        def recording_block(value: object) -> object:
            assert scan_returned
            blocked.append(value)
            return value

        clock_samples = iter((100.0, 101.0))

        def clock() -> float:
            if scan_returned:
                assert blocked
            return next(clock_samples)

        monkeypatch.setattr(jax.lax, "scan", recording_scan)
        monkeypatch.setattr(jax, "block_until_ready", recording_block)
        monkeypatch.setattr(module, "time", SimpleNamespace(time=clock))

        result = run_cbp_learning_loop(learner, state, observations, targets)

        assert len(blocked) == 1
        blocked_state, blocked_metrics, blocked_replacements = blocked[0]
        assert blocked_state is not None
        assert blocked_metrics is result.per_head_metrics
        assert blocked_replacements is result.replacements_made
        assert result.state.mlp_state.uptime_s == state.mlp_state.uptime_s + 1.0


# ======================================================================

# Tracker dataclass
# ======================================================================



class TestTrackerDataclass:
    """ContinualBackpropTracker is a thin handle bundling config + sparsity."""

    def test_tracker_construct(self):
        tracker = ContinualBackpropTracker(
            config=ContinualBackpropConfig(
                decay_rate=0.95,
                replacement_rate=1e-3,
                maturity_threshold=50,
                enabled=True,
            ),
            sparsity=0.5,
        )
        assert tracker.config.decay_rate == 0.95
        assert tracker.sparsity == 0.5


# ======================================================================

# Config validation and roundtrip
# ======================================================================



class TestContinualBackpropConfigValidation:
    """Configuration rejects values that cannot be consumed safely by JAX."""

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("decay_rate", float("nan")),
            ("decay_rate", float("inf")),
            ("decay_rate", -0.1),
            ("decay_rate", 1.0),
            ("replacement_rate", float("nan")),
            ("replacement_rate", float("inf")),
            ("replacement_rate", -0.1),
            ("replacement_rate", 1.1),
            ("maturity_threshold", -1),
            ("maturity_threshold", 1.5),
            ("maturity_threshold", np.iinfo(np.int32).max + 1),
            ("enabled", 1),
        ],
    )
    def test_rejects_invalid_fields(self, field: str, value: object) -> None:
        with pytest.raises(ValueError, match=field):
            ContinualBackpropConfig(**{field: value})  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "field",
        ["decay_rate", "replacement_rate", "maturity_threshold", "enabled"],
    )
    def test_rejects_class_spoofed_values(self, field: str) -> None:
        class SpoofedScalar:
            @property
            def __class__(self) -> type[int]:
                return int

            def __int__(self) -> int:
                return 1

            def __float__(self) -> float:
                return 0.5

        with pytest.raises(ValueError, match=field):
            ContinualBackpropConfig(  # type: ignore[arg-type]
                **{field: SpoofedScalar()}
            )

    def test_canonicalizes_supported_numpy_scalars_and_roundtrips(self) -> None:
        config = ContinualBackpropConfig(
            decay_rate=np.float64(0.9),
            replacement_rate=np.float32(0.25),
            maturity_threshold=np.int64(7),
            enabled=False,
        )
        assert type(config.decay_rate) is float
        assert type(config.replacement_rate) is float
        assert type(config.maturity_threshold) is int
        assert type(config.enabled) is bool
        assert ContinualBackpropConfig.from_config(config.to_config()) == config

    @pytest.mark.parametrize("base", [np.float32, np.float64])
    def test_rejects_hostile_numpy_float_subclasses(self, base: type[np.floating]) -> None:
        class LyingFloat(base):  # type: ignore[misc, valid-type]
            def as_integer_ratio(self) -> tuple[int, int]:
                return (1, 2)

        class RaisingFloat(base):  # type: ignore[misc, valid-type]
            def as_integer_ratio(self) -> tuple[int, int]:
                raise RuntimeError("must not run")

        for value in (LyingFloat(float("nan")), RaisingFloat(0.5)):
            with pytest.raises(ValueError, match="decay_rate"):
                ContinualBackpropConfig(decay_rate=value)  # type: ignore[arg-type]

    def test_rejects_hostile_numpy_integer_subclasses(self) -> None:
        class LyingInt(np.int64):
            def __int__(self) -> int:
                return 7

        class RaisingInt(np.int64):
            def __int__(self) -> int:
                raise RuntimeError("must not run")

        for value in (LyingInt(-1), RaisingInt(7)):
            with pytest.raises(ValueError, match="maturity_threshold"):
                ContinualBackpropConfig(maturity_threshold=value)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "value",
        [
            np.int8(7),
            np.int16(7),
            np.int32(7),
            np.int64(7),
            np.longlong(7),
            np.uint64(7),
            np.ulonglong(7),
        ],
    )
    def test_canonicalizes_supported_numpy_integer_widths(self, value: np.integer) -> None:
        config = ContinualBackpropConfig(maturity_threshold=value)  # type: ignore[arg-type]
        assert config.maturity_threshold == 7
        assert type(config.maturity_threshold) is int


class TestConfigRoundtrip:
    """to_config/from_config preserves CBP config + learner hyperparameters."""

    def test_roundtrip(self):
        learner = CBPMultiHeadMLPLearner(
            n_heads=2,
            hidden_sizes=(16, 8),
            cbp_config=ContinualBackpropConfig(
                decay_rate=0.97,
                replacement_rate=2e-4,
                maturity_threshold=200,
                enabled=True,
            ),
            step_size=0.05,
            sparsity=0.5,
        )
        cfg = learner.to_config()
        assert cfg["type"] == "CBPMultiHeadMLPLearner"
        rebuilt = CBPMultiHeadMLPLearner.from_config(cfg)
        cfg2 = rebuilt.to_config()
        assert cfg2 == cfg


class TestCBPWrapperConstructorIdentities:
    """CBP replacement/activation copies reject bool and non-finite identities."""

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"use_layer_norm": 1}, "use_layer_norm"),
            ({"use_layer_norm": 0}, "use_layer_norm"),
            ({"sparsity": True}, "sparsity"),
            ({"sparsity": False}, "sparsity"),
            ({"sparsity": float("nan")}, "sparsity"),
            ({"sparsity": 1.1}, "sparsity"),
            ({"leaky_relu_slope": True}, "leaky_relu_slope"),
            ({"leaky_relu_slope": float("inf")}, "leaky_relu_slope"),
            ({"leaky_relu_slope": -0.1}, "leaky_relu_slope"),
            ({"step_size": True}, "step_size"),
            ({"step_size": float("nan")}, "step_size"),
            ({"step_size": float("inf")}, "step_size"),
            ({"step_size": 0.0}, "step_size"),
            ({"step_size": -0.1}, "step_size"),
            ({"gamma": True}, "gamma"),
            ({"gamma": float("nan")}, "gamma"),
            ({"gamma": 1.5}, "gamma"),
            ({"utility_decay": 1.0}, "utility_decay"),
            ({"cbp_config": False}, "cbp_config"),
            ({"cbp_config": 0}, "cbp_config"),
        ],
    )
    def test_multihead_rejects_identity_aliases(
        self, kwargs: dict[str, object], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            CBPMultiHeadMLPLearner(n_heads=1, hidden_sizes=(4,), **kwargs)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"use_layer_norm": 1}, "use_layer_norm"),
            ({"sparsity": True}, "sparsity"),
            ({"leaky_relu_slope": True}, "leaky_relu_slope"),
            ({"step_size": True}, "step_size"),
            ({"step_size": float("nan")}, "step_size"),
            ({"utility_decay": 1.0}, "utility_decay"),
            ({"cbp_config": False}, "cbp_config"),
        ],
    )
    def test_single_head_adapter_rejects_identity_aliases(
        self, kwargs: dict[str, object], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            CBPMLPLearner(hidden_sizes=(4,), **kwargs)  # type: ignore[arg-type]

    def test_tracker_rejects_boolean_sparsity(self) -> None:
        with pytest.raises(ValueError, match="sparsity"):
            ContinualBackpropTracker(
                config=ContinualBackpropConfig(),
                sparsity=True,  # type: ignore[arg-type]
            )

    def test_canonicalizes_numpy_sparsity_and_slope(self) -> None:
        learner = CBPMultiHeadMLPLearner(
            n_heads=1,
            hidden_sizes=(4,),
            sparsity=np.float64(0.25),
            leaky_relu_slope=np.float32(0.02),
            use_layer_norm=False,
        )
        assert type(learner._sparsity) is float
        assert type(learner._leaky_relu_slope) is float
        assert learner._sparsity == pytest.approx(0.25)
        assert learner._leaky_relu_slope == pytest.approx(0.02)
        assert learner._use_layer_norm is False

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("decay_rate", 1),
            ("replacement_rate", np.float32(0.1)),
            ("maturity_threshold", np.int32(1)),
            ("enabled", 1),
        ],
    )
    def test_cbp_config_parser_requires_exact_json_scalars(
        self,
        field: str,
        value: object,
    ) -> None:
        payload = ContinualBackpropConfig().to_config()
        payload[field] = value
        with pytest.raises(ValueError, match="serialized"):
            ContinualBackpropConfig.from_config(payload)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("n_heads", np.int32(1)),
            ("hidden_sizes", [np.int32(4)]),
            ("sparsity", 0),
            ("gamma", np.float32(0.0)),
            ("use_layer_norm", 1),
            ("per_head_gamma_lamda", [np.float32(0.0)]),
        ],
    )
    def test_wrapper_parser_requires_exact_json_scalars(
        self,
        field: str,
        value: object,
    ) -> None:
        payload = CBPMultiHeadMLPLearner(
            n_heads=1,
            hidden_sizes=(4,),
            per_head_gamma_lamda=(0.0,),
        ).to_config()
        payload[field] = value
        with pytest.raises(ValueError, match="serialized"):
            CBPMultiHeadMLPLearner.from_config(payload)


def test_replacement_resets_optimizer_state_and_traces() -> None:
    """A fresh unit must not inherit the dead unit's adaptation history.

    The reference GnT implementation resets the optimizer slots of a
    replaced feature along with its weights, and MLPLearner.
    reset_dormant_neurons re-initializes optimizer-state slices from
    init_for_shape for the same reason: a step-size-adapting optimizer
    whose per-weight state survives the replacement hands the newborn
    unit the collapsed step-sizes of the unit it replaced.
    """
    hidden = (6,)
    optimizer = Autostep(initial_step_size=0.01)
    learner = MultiHeadMLPLearner(n_heads=1, hidden_sizes=hidden, optimizer=optimizer)
    mlp_state = learner.init(32, jr.key(0))

    key = jr.key(3)
    for i in range(60):
        obs = jr.normal(jr.fold_in(key, i), (32,), jnp.float32)
        target = jnp.array([float(jnp.sum(obs))], jnp.float32)
        mlp_state = learner.update(mlp_state, obs, target).state

    cbp_state = init_cbp_state(mlp_state, hidden, jr.key(7))
    cbp_state = cbp_state.replace(
        utilities=(jnp.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0], jnp.float32),),
        ages=(jnp.full((6,), 500, jnp.int32),),
        replacement_accumulators=jnp.array([1.0], jnp.float32),
    )
    config = ContinualBackpropConfig(
        decay_rate=0.99, replacement_rate=1.0, maturity_threshold=100
    )

    new_mlp, _new_cbp, replaced = replace_units_with_flags(
        mlp_state,
        cbp_state,
        config,
        0.9,
        learner.optimizer,
        learner.head_optimizer,
    )
    assert bool(replaced[0])

    fresh = optimizer.init_for_shape((6, 32))
    chex.assert_trees_all_close(
        new_mlp.trunk_optimizer_states[0].step_sizes[0],
        fresh.step_sizes[0],
    )
    chex.assert_trees_all_close(
        new_mlp.trunk_traces[0][0], jnp.zeros(32, dtype=jnp.float32)
    )
    chex.assert_trees_all_close(
        new_mlp.head_traces[0][0][:, 0], jnp.zeros(1, dtype=jnp.float32)
    )
    fresh_head = optimizer.init_for_shape(new_mlp.head_params.weights[0].shape)
    chex.assert_trees_all_close(
        new_mlp.head_optimizer_states[0][0].step_sizes[:, 0],
        fresh_head.step_sizes[:, 0],
    )

    surviving = np.asarray(mlp_state.trunk_optimizer_states[0].step_sizes[1])
    chex.assert_trees_all_close(
        new_mlp.trunk_optimizer_states[0].step_sizes[1], jnp.asarray(surviving)
    )


def test_wrapper_replacement_resets_learned_adaptation_history() -> None:
    optimizer = Autostep(initial_step_size=0.01)
    wrapper = CBPMultiHeadMLPLearner(
        n_heads=1, hidden_sizes=(4, 3), optimizer=optimizer,
        gamma=0.0, lamda=0.0, sparsity=0.0,
        cbp_config=ContinualBackpropConfig(replacement_rate=1.0, maturity_threshold=20),
    )
    state = wrapper.init(3, jr.key(801))
    for step in range(10):
        obs = jr.normal(jr.fold_in(jr.key(802), step), (3,))
        state = wrapper.update(state, obs, jnp.array([2.0])).state
    state = state.replace(cbp_state=state.cbp_state.replace(
        ages=tuple(jnp.full_like(age, 100) for age in state.cbp_state.ages),
    ))
    result = wrapper.update(state, jnp.array([0.3, 0.5, -0.2]), jnp.array([1.0]))
    for layer, age in enumerate(result.state.cbp_state.ages):
        replaced = np.flatnonzero(np.asarray(age) == 0)
        assert len(replaced) == 1
        unit = int(replaced[0])
        opt = result.state.mlp_state.trunk_optimizer_states[2 * layer]
        fresh = optimizer.init_for_shape(opt.step_sizes.shape)
        chex.assert_trees_all_equal(opt.step_sizes[unit], fresh.step_sizes[unit])
        chex.assert_trees_all_equal(opt.traces[unit], fresh.traces[unit])
        np.testing.assert_array_equal(result.state.mlp_state.trunk_traces[2 * layer][unit], 0.0)


# ======================================================================

# Published bias-corrected utility (Dohare et al. 2024, Eq. 8)
# ======================================================================



def _warm_utility_ema(steps: int, contribution: float, decay: float) -> tuple[float, int]:
    """Drive ``update_utility`` for ``steps`` steps on one unit.

    Returns the resulting ``(utility, age)`` for a unit that saw the same
    ``|activation * gradient|`` product on every step.
    """
    state = ContinualBackpropState(  # type: ignore[call-arg]
        utilities=(jnp.zeros(1, dtype=jnp.float32),),
        ages=(jnp.zeros(1, dtype=jnp.int32),),
        replacement_accumulators=jnp.zeros(1, dtype=jnp.float32),
        rng_key=jr.key(0),
    )
    activations = (jnp.array([contribution], dtype=jnp.float32),)
    grads = (jnp.ones(1, dtype=jnp.float32),)
    for _ in range(steps):
        state = update_utility(state, activations, grads, decay)
    return float(state.utilities[0][0]), int(state.ages[0][0])


class TestPublishedBiasCorrectedUtility:
    """Replacement must rank units by the *bias-corrected* utility.

    Dohare, Hernandez-Garcia, Lan, Rahman, Mahmood & Sutton (2024), "Loss of
    plasticity in deep continual learning", *Nature* 632, pp. 768-774,
    Eq. 8::

        u_hat[l, i, t] = u[l, i, t] / (1 - eta ** a[l, i, t])

    where ``a`` is the *per-unit* age.  The authors' released implementation
    (https://github.com/shibhansh/loss-of-plasticity,
    ``lop/algos/gnt.py::GnT.update_utility`` /
    ``GnT.test_features``) computes

        bias_correction = 1 - self.decay_rate ** self.ages[layer_idx]
        self.bias_corrected_util[layer_idx] = self.util[layer_idx] / bias_correction

    and then selects with
    ``torch.topk(-self.bias_corrected_util[i][eligible_feature_indices], ...)``.
    ``lop/algos/cbp_linear.py`` and ``lop/algos/cbp_conv.py`` use the same
    per-unit-age correction.

    The correction does not cancel across units: every replaced unit has its
    age reset to 0, so eligible units genuinely differ in age and therefore in
    warm-up bias.  Ranking on the raw EMA systematically understates the
    utility of the youngest eligible units -- exactly the units the maturity
    threshold exists to protect (paper, Section "Continual backpropagation":
    "initializing the outgoing weight to zero makes the new unit vulnerable to
    immediate reinitialized as it has zero utility").
    """

    DECAY = 0.99
    MATURITY = 100
    # Steps chosen so the two units are genuinely distinguishable: the young
    # unit is at exactly the maturity threshold (warm-up factor 1 - 0.99**100
    # = 0.6340), the old unit is effectively fully warm (1 - 0.99**700
    # = 0.99909).
    YOUNG_STEPS = 100
    OLD_STEPS = 700
    YOUNG_CONTRIBUTION = 1.0
    OLD_CONTRIBUTION = 0.9

    def _crafted_layer(self) -> tuple[jnp.ndarray, jnp.ndarray, float, float]:
        young_util, young_age = _warm_utility_ema(
            self.YOUNG_STEPS, self.YOUNG_CONTRIBUTION, self.DECAY
        )
        old_util, old_age = _warm_utility_ema(
            self.OLD_STEPS, self.OLD_CONTRIBUTION, self.DECAY
        )
        assert young_age == self.YOUNG_STEPS
        assert old_age == self.OLD_STEPS
        utility = jnp.array([young_util, old_util], dtype=jnp.float32)
        age = jnp.array([young_age, old_age], dtype=jnp.int32)
        return utility, age, young_util, old_util

    def test_raw_and_published_rankings_actually_disagree(self) -> None:
        """Pin that this fixture discriminates -- it cannot pass by coincidence."""
        utility, age, young_util, old_util = self._crafted_layer()

        # Raw EMAs: the young unit reads LOWER even though its steady-state
        # contribution (1.0) is strictly larger than the old unit's (0.9).
        assert young_util < old_util
        assert int(jnp.argmin(utility)) == 0

        # Bias-corrected utilities recover the true steady-state contributions
        # and reverse the ranking.
        corrected = utility / (1.0 - self.DECAY ** age.astype(jnp.float32))
        assert float(corrected[0]) == pytest.approx(self.YOUNG_CONTRIBUTION, abs=2e-3)
        assert float(corrected[1]) == pytest.approx(self.OLD_CONTRIBUTION, abs=2e-3)
        assert float(corrected[0]) > float(corrected[1])
        assert int(jnp.argmin(corrected)) == 1

    def test_selector_uses_bias_corrected_utility(self) -> None:
        utility, age, _, _ = self._crafted_layer()

        idx, has_candidate = _select_replacement_index(
            utility, age, self.MATURITY, self.DECAY
        )
        assert bool(has_candidate)
        # Published rule replaces unit 1 (lowest bias-corrected utility, 0.9).
        # The raw-EMA rule would have replaced unit 0 (see the test above).
        assert int(idx) == 1

    def test_replacement_path_reinitializes_the_published_unit(self) -> None:
        utility, age, _, _ = self._crafted_layer()

        learner = MultiHeadMLPLearner(n_heads=1, hidden_sizes=(2,), sparsity=0.0)
        mlp_state = learner.init(feature_dim=3, key=jr.key(0))
        cbp_state = ContinualBackpropState(  # type: ignore[call-arg]
            utilities=(utility,),
            ages=(age,),
            # Full budget so the single allowed replacement fires this step.
            replacement_accumulators=jnp.ones(1, dtype=jnp.float32),
            rng_key=jr.key(1),
        )
        config = ContinualBackpropConfig(
            decay_rate=self.DECAY,
            replacement_rate=0.0,
            maturity_threshold=self.MATURITY,
            enabled=True,
        )

        _new_mlp, new_cbp, replaced = replace_units_with_flags(
            mlp_state, cbp_state, config, sparsity=0.0
        )
        assert bool(replaced[0])
        # A replaced unit has its age and utility reset to 0.
        assert int(new_cbp.ages[0][1]) == 0
        assert float(new_cbp.utilities[0][1]) == 0.0
        # The younger, higher-true-utility unit is untouched.
        assert int(new_cbp.ages[0][0]) == self.YOUNG_STEPS



@pytest.mark.parametrize("disable_jit", [True, False])
def test_cbp_replaces_lowest_finite_utility_when_debiasing_overflows(disable_jit):
    learner = MultiHeadMLPLearner(n_heads=1, hidden_sizes=(3,), sparsity=0.0)
    mlp = learner.init(feature_dim=1, key=jr.key(42))
    cbp = init_cbp_state(mlp, (3,), key=jr.key(7)).replace(
        utilities=(jnp.array([0.0, 2e38, 1e38], dtype=jnp.float32),),
        ages=(jnp.array([0, 1, 1], dtype=jnp.int32),),
        replacement_accumulators=jnp.array([1.0], dtype=jnp.float32),
    )
    config = ContinualBackpropConfig(
        decay_rate=0.99, replacement_rate=1.0, maturity_threshold=1
    )
    with jax.disable_jit(disable_jit):
        _, updated, flags = jax.jit(
            lambda m, c: replace_units_with_flags(m, c, config, 0.0)
        )(mlp, cbp)
    assert bool(flags[0])
    np.testing.assert_array_equal(np.asarray(updated.ages[0]), [0, 1, 0])
    np.testing.assert_array_equal(
        np.asarray(updated.utilities[0][:2]), np.asarray(cbp.utilities[0][:2])
    )


@pytest.mark.parametrize("disable_jit", [True, False])
def test_cbp_ranking_fallback_preserves_finite_scores_and_rejects_poison(disable_jit):
    select = jax.jit(lambda u, a: _select_replacement_index(u, a, 1, 0.99))
    with jax.disable_jit(disable_jit):
        for utilities, ages, expected, available in (
            ([jnp.nan, jnp.inf, 1e38], [1, 1, 1], 2, True),
            ([0.0, 2e38, 1e38], [0, 1, 2], 2, True),
            ([0.0, 2e38, 1e-30], [0, 1, 1], 2, True),
            ([0.0, 2.0, 1.0], [0, 1, 1], 2, True),
            ([0.0, 2e38, 1e38], [0, 0, 0], -1, False),
            ([jnp.nan, jnp.inf, -jnp.inf], [1, 1, 1], -1, False),
        ):
            index, found = select(
                jnp.array(utilities, dtype=jnp.float32), jnp.array(ages, dtype=jnp.int32)
            )
            assert int(index) == expected
            assert bool(found) == available


def test_trunk_layer_activations_and_update_preserve_layer_norm_on_overflow() -> None:
    weights = (
        jnp.array([[2e19], [-2e19]], dtype=jnp.float32),
        jnp.array([[2e19, 0.0], [0.0, -2e19], [0.0, 0.0]], dtype=jnp.float32),
    )
    biases = (
        jnp.zeros(2, dtype=jnp.float32),
        jnp.zeros(3, dtype=jnp.float32),
    )
    observation = jnp.array([1.0], dtype=jnp.float32)
    activations = _trunk_layer_activations(
        weights, biases, observation, leaky_relu_slope=0.01, use_layer_norm=True
    )
    np.testing.assert_allclose(
        np.asarray(activations[0]),
        np.array([1.0, -0.01], dtype=np.float32),
        rtol=1e-5,
    )
    scaled_projection = np.array([1.0, 0.01, 0.0], dtype=np.float64)
    contrast = (scaled_projection - scaled_projection.mean()) / scaled_projection.std()
    expected = np.where(contrast >= 0.0, contrast, 0.01 * contrast)
    np.testing.assert_allclose(activations[1], expected, rtol=1e-5)

    learner = CBPMultiHeadMLPLearner(
        n_heads=1,
        hidden_sizes=(2, 3),
        cbp_config=ContinualBackpropConfig(
            decay_rate=0.5, replacement_rate=0.0, maturity_threshold=100
        ),
        step_size=1e-6,
        sparsity=0.0,
        use_layer_norm=True,
    )
    state = learner.init(feature_dim=1, key=jr.key(0))
    state = state.replace(
        mlp_state=state.mlp_state.replace(
            trunk_params=state.mlp_state.trunk_params.replace(
                weights=weights, biases=biases
            ),
            head_params=state.mlp_state.head_params.replace(
                weights=(jnp.array([[1.0, 2.0, 3.0]], dtype=jnp.float32),),
                biases=(jnp.zeros(1, dtype=jnp.float32),),
            ),
        )
    )
    result = learner.update(state, observation, jnp.array([2.0], dtype=jnp.float32))
    chex.assert_tree_all_finite(result.state.cbp_state.utilities)
    assert float(jnp.max(result.state.cbp_state.utilities[0])) > 0.0
    assert float(jnp.max(result.state.cbp_state.utilities[1])) > 0.0


def test_update_freezes_cbp_state_and_replacement_when_all_heads_inactive() -> None:
    learner = CBPMultiHeadMLPLearner(
        n_heads=2,
        hidden_sizes=(2,),
        cbp_config=ContinualBackpropConfig(
            decay_rate=0.5, replacement_rate=1.0, maturity_threshold=1
        ),
        sparsity=0.0,
    )
    state = learner.init(feature_dim=2, key=jr.key(0))
    active = learner.update(
        state,
        jnp.array([1.0, -0.5], dtype=jnp.float32),
        jnp.array([1.0, -1.0], dtype=jnp.float32),
    ).state
    inactive = learner.update(
        active,
        jnp.array([1.0, -0.5], dtype=jnp.float32),
        jnp.array([jnp.nan, jnp.nan], dtype=jnp.float32),
    )
    assert not bool(jnp.any(inactive.replacements_made))
    assert int(inactive.state.mlp_state.step_count) == int(active.mlp_state.step_count) + 1
    chex.assert_trees_all_equal(
        inactive.state.cbp_state.replace(
            rng_key=jr.key_data(inactive.state.cbp_state.rng_key)
        ),
        active.cbp_state.replace(rng_key=jr.key_data(active.cbp_state.rng_key)),
    )
    chex.assert_trees_all_equal(
        inactive.state.mlp_state.trunk_params,
        active.mlp_state.trunk_params,
    )
    chex.assert_trees_all_equal(
        inactive.state.mlp_state.head_params,
        active.mlp_state.head_params,
    )


def test_replace_units_resets_head_optimizer_without_trunk_optimizer() -> None:
    head_opt = Autostep(initial_step_size=0.01)
    learner = MultiHeadMLPLearner(
        n_heads=1,
        hidden_sizes=(3,),
        head_optimizer=head_opt,
        sparsity=0.0,
    )
    mlp_state = learner.init(2, jr.key(0))
    for step in range(5):
        obs = jr.normal(jr.fold_in(jr.key(1), step), (2,))
        mlp_state = learner.update(mlp_state, obs, jnp.array([1.0])).state
    mlp_state = mlp_state.replace(
        head_traces=((jnp.array([[0.5, 0.6, 0.7]], dtype=jnp.float32), jnp.zeros(1)),)
    )
    cbp_state = init_cbp_state(mlp_state, (3,), jr.key(2)).replace(
        utilities=(jnp.array([0.0, 1.0, 1.0], dtype=jnp.float32),),
        ages=(jnp.full((3,), 10, dtype=jnp.int32),),
        replacement_accumulators=jnp.array([1.0], dtype=jnp.float32),
    )
    config = ContinualBackpropConfig(replacement_rate=1.0, maturity_threshold=1)
    new_mlp, _, replaced = replace_units_with_flags(
        mlp_state,
        cbp_state,
        config,
        0.0,
        optimizer=None,
        head_optimizer=head_opt,
    )
    assert bool(replaced[0])
    fresh_head = head_opt.init_for_shape((1, 3))
    chex.assert_trees_all_close(
        new_mlp.head_optimizer_states[0][0].step_sizes[:, 0],
        fresh_head.step_sizes[:, 0],
    )
    assert float(new_mlp.head_traces[0][0][0, 0]) == 0.0


@pytest.mark.parametrize("with_normalizer", [False, True], ids=["raw", "normalized"])
def test_cbp_float64_inputs_under_x64_keep_float32_compute_dtype(with_normalizer: bool) -> None:
    """Float64 observation/targets must not promote the float32 CBP state under x64.

    Under ``jax_enable_x64`` callers commonly build inputs with default dtypes
    (``jr.normal``, ``jnp.array([...])``), which are float64. The CBP utility
    recompute builds its loss from the raw ``observation`` and ``targets``, so
    its activation gradients -- and thus ``cbp_state.utilities`` -- promote to
    float64 while the refused branch returns the float32 ``state``; the
    ``select_transaction`` ``lax.cond`` then raises instead of committing or
    refusing.
    """

    def run(observation: jax.Array, targets: jax.Array) -> CBPUpdateResult:
        learner = CBPMultiHeadMLPLearner(
            n_heads=2,
            hidden_sizes=(8,),
            cbp_config=ContinualBackpropConfig(
                decay_rate=0.99, replacement_rate=0.05, maturity_threshold=10
            ),
            step_size=0.05,
            sparsity=0.0,
            normalizer=EMANormalizer() if with_normalizer else None,
        )
        state = learner.init(feature_dim=4, key=jr.key(42))
        return learner.update(state, observation, targets)

    observation_values = [0.5, -1.25, 2.0, 0.1]
    target_values = [0.5, -0.3]
    expected = run(
        jnp.asarray(observation_values, dtype=jnp.float32),
        jnp.asarray(target_values, dtype=jnp.float32),
    )
    with jax.enable_x64():
        observation = jnp.asarray(observation_values, dtype=jnp.float64)
        targets = jnp.asarray(target_values, dtype=jnp.float64)
        assert observation.dtype == jnp.float64
        assert targets.dtype == jnp.float64
        result = run(observation, targets)

    def comparable(result: CBPUpdateResult) -> CBPUpdateResult:
        # ``birth_timestamp`` and ``uptime_s`` are host-only wall-clock metadata.
        mlp_state = result.state.mlp_state.replace(  # type: ignore[attr-defined]
            birth_timestamp=jnp.zeros((), dtype=jnp.float32),
            uptime_s=jnp.zeros((), dtype=jnp.float32),
        )
        state = result.state.replace(mlp_state=mlp_state)  # type: ignore[attr-defined]
        return result.replace(state=state)  # type: ignore[attr-defined]

    result, expected = comparable(result), comparable(expected)
    chex.assert_trees_all_equal_dtypes(result, expected)
    chex.assert_trees_all_equal(result, expected)
    for leaf in jax.tree.leaves(result):
        if jnp.issubdtype(leaf.dtype, jnp.floating):
            assert leaf.dtype == jnp.float32
