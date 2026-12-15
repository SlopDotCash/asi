"""Tests for the partial-observation stream wrapper (Step 3 Phase D)."""

from __future__ import annotations

import math
from fractions import Fraction

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from alberta_framework.streams.partial_observation import (
    MaskMode,
    PartialObservationState,
    PartialObservationWrapper,
)
from alberta_framework.streams.synthetic import RandomWalkStream


class TestFixed:
    def test_fixed_mask_hides_correct_channels(self) -> None:
        inner = RandomWalkStream(feature_dim=5, drift_rate=0.0, noise_std=0.0)
        mask = jnp.array([True, False, True, False, True])
        w = PartialObservationWrapper(inner, mode=MaskMode.FIXED, fixed_mask=mask)
        state = w.init(jr.key(0))
        ts, _ = w.step(state, jnp.array(0))
        # Hidden channels (indices 1, 3) should be 0
        assert float(ts.observation[1]) == 0.0
        assert float(ts.observation[3]) == 0.0

    def test_target_unchanged(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        mask = jnp.array([False] * 4)  # hide everything
        w = PartialObservationWrapper(inner, mode=MaskMode.FIXED, fixed_mask=mask)
        state = w.init(jr.key(7))
        ts, _ = w.step(state, jnp.array(0))
        # Even with all observations hidden, target is whatever the inner produced
        chex.assert_tree_all_finite(ts.target)

    def test_no_fixed_mask_raises(self) -> None:
        inner = RandomWalkStream(feature_dim=3, drift_rate=0.0)
        with pytest.raises(ValueError, match="fixed_mask"):
            PartialObservationWrapper(inner, mode=MaskMode.FIXED, fixed_mask=None)

    def test_wrong_mask_shape_raises(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        bad_mask = jnp.array([True, False, True])
        with pytest.raises(ValueError, match="fixed_mask shape"):
            PartialObservationWrapper(inner, mode=MaskMode.FIXED, fixed_mask=bad_mask)


class TestRandom:
    def test_random_keep_fraction(self) -> None:
        inner = RandomWalkStream(feature_dim=10, drift_rate=0.0, noise_std=0.0)
        # Make features non-zero so we can detect masking
        w = PartialObservationWrapper(
            inner, mode=MaskMode.RANDOM, mask_prob=0.5
        )
        state = w.init(jr.key(0))
        # Sample many steps
        kept = []
        for i in range(500):
            ts, state = w.step(state, jnp.array(i))
            # Count non-zero channels (approximation of "kept")
            kept.append(float(jnp.sum(ts.observation != 0.0)))
        mean_kept = float(np.mean(kept))
        # Should be roughly 5 out of 10 (mask_prob = 0.5)
        assert 3.5 < mean_kept < 6.5, f"mean_kept={mean_kept}, expected ~5"

    def test_random_invalid_mask_prob(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        with pytest.raises(ValueError, match="mask_prob"):
            PartialObservationWrapper(
                inner, mode=MaskMode.RANDOM, mask_prob=1.5
            )

    def test_random_rejects_bool_mask_prob(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        with pytest.raises(ValueError, match="mask_prob"):
            PartialObservationWrapper(inner, mode=MaskMode.RANDOM, mask_prob=True)

    def test_random_rejects_non_real_mask_prob(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        with pytest.raises(ValueError, match="mask_prob"):
            PartialObservationWrapper(
                inner,
                mode=MaskMode.RANDOM,
                mask_prob="0.5",  # type: ignore[arg-type]
            )

    def test_random_rejects_nan_mask_prob(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        with pytest.raises(ValueError, match="mask_prob"):
            PartialObservationWrapper(
                inner, mode=MaskMode.RANDOM, mask_prob=float("nan")
            )

    def test_random_rejects_class_spoofed_non_real_mask_prob(self) -> None:
        """A ``__class__``-spoofed object must not bypass validation.

        ``isinstance(value, Real)`` consults the overridable ``__class__``
        attribute, so an object that fakes ``__class__ == float`` would pass
        an ``isinstance``-based gate. The gate must instead check
        ``type(value)`` directly. A spoof whose comparison dunder hooks raise
        must still surface a clean ``ValueError``, not the raw exception.
        """

        class Spoof:
            @property
            def __class__(self) -> type:  # type: ignore[override]
                return float

            def __le__(self, other: object) -> bool:
                raise RuntimeError("untrusted __le__ hook executed")

            def __ge__(self, other: object) -> bool:
                raise RuntimeError("untrusted __ge__ hook executed")

            def __float__(self) -> float:
                raise RuntimeError("untrusted __float__ hook executed")

        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        with pytest.raises(ValueError, match="mask_prob"):
            PartialObservationWrapper(inner, mode=MaskMode.RANDOM, mask_prob=Spoof())

    def test_random_normalizes_hostile_real_failure_without_repr(self) -> None:
        class HostileFloat(float):
            def as_integer_ratio(self) -> tuple[int, int]:
                raise RuntimeError("untrusted ratio hook")

            def __repr__(self) -> str:
                raise AssertionError("repr hook executed")

        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        with pytest.raises(ValueError, match="mask_prob"):
            PartialObservationWrapper(
                inner,
                mode=MaskMode.RANDOM,
                mask_prob=HostileFloat(0.5),
            )


class TestPeriodic:
    def test_periodic_cycles(self) -> None:
        inner = RandomWalkStream(feature_dim=3, drift_rate=0.0, noise_std=0.0)
        schedule = (
            jnp.array([True, False, False]),
            jnp.array([False, True, False]),
            jnp.array([False, False, True]),
        )
        w = PartialObservationWrapper(
            inner, mode=MaskMode.PERIODIC, schedule=schedule
        )
        state = w.init(jr.key(42))

        # Step 0: only channel 0 visible
        ts0, state = w.step(state, jnp.array(0))
        assert float(ts0.observation[1]) == 0.0
        assert float(ts0.observation[2]) == 0.0

        # Step 1: only channel 1 visible
        ts1, state = w.step(state, jnp.array(1))
        assert float(ts1.observation[0]) == 0.0
        assert float(ts1.observation[2]) == 0.0

        # Step 2: only channel 2 visible
        ts2, state = w.step(state, jnp.array(2))
        assert float(ts2.observation[0]) == 0.0
        assert float(ts2.observation[1]) == 0.0

        # Step 3: cycle returns to channel 0
        ts3, state = w.step(state, jnp.array(3))
        assert float(ts3.observation[1]) == 0.0
        assert float(ts3.observation[2]) == 0.0

    def test_periodic_no_schedule_raises(self) -> None:
        inner = RandomWalkStream(feature_dim=3, drift_rate=0.0)
        with pytest.raises(ValueError, match="schedule"):
            PartialObservationWrapper(inner, mode=MaskMode.PERIODIC, schedule=None)

    def test_periodic_empty_schedule_raises(self) -> None:
        inner = RandomWalkStream(feature_dim=3, drift_rate=0.0)
        with pytest.raises(ValueError, match="schedule"):
            PartialObservationWrapper(inner, mode=MaskMode.PERIODIC, schedule=())

    def test_periodic_rejects_masks_with_extra_axis(self) -> None:
        inner = RandomWalkStream(feature_dim=3, drift_rate=0.0)
        schedule = (jnp.array([[True], [False], [True]]),)
        with pytest.raises(ValueError, match="schedule masks"):
            PartialObservationWrapper(
                inner, mode=MaskMode.PERIODIC, schedule=schedule
            )


class TestScanCompatibility:
    def test_scan_with_fixed_mask(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        mask = jnp.array([True, False, True, False])
        w = PartialObservationWrapper(inner, mode=MaskMode.FIXED, fixed_mask=mask)
        state = w.init(jr.key(99))

        def step_fn(s: PartialObservationState, idx: jax.Array):
            ts, ns = w.step(s, idx)
            return ns, ts.observation

        final_state, observations = jax.lax.scan(step_fn, state, jnp.arange(20))
        chex.assert_shape(observations, (20, 4))
        # Hidden columns should all be zero
        chex.assert_trees_all_close(observations[:, 1], jnp.zeros(20))
        chex.assert_trees_all_close(observations[:, 3], jnp.zeros(20))

    def test_scan_with_random_mask_advances_key(self) -> None:
        inner = RandomWalkStream(feature_dim=3, drift_rate=0.0)
        w = PartialObservationWrapper(
            inner, mode=MaskMode.RANDOM, mask_prob=0.5
        )
        state = w.init(jr.key(0))

        def step_fn(s: PartialObservationState, idx: jax.Array):
            ts, ns = w.step(s, idx)
            return ns, ts.observation

        final_state, observations = jax.lax.scan(step_fn, state, jnp.arange(50))
        # Key should have advanced
        assert not jnp.all(final_state.key == jr.key(0))


class TestDeterminism:
    @pytest.mark.parametrize(
        "key",
        [
            pytest.param(jr.PRNGKey(123), id="legacy-key-words"),
            pytest.param(jr.key(123, impl="rbg"), id="typed-rbg"),
        ],
    )
    def test_init_rejects_keys_outside_typed_threefry_contract(
        self, key: jax.Array
    ) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        wrapper = PartialObservationWrapper(
            inner, mode=MaskMode.RANDOM, mask_prob=0.5
        )

        with pytest.raises(ValueError, match="typed scalar threefry2x32"):
            wrapper.init(key)

    def test_random_mode_deterministic_with_fixed_seed(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        w = PartialObservationWrapper(
            inner, mode=MaskMode.RANDOM, mask_prob=0.5
        )

        def run() -> jax.Array:
            state = w.init(jr.key(123))
            obs_collected = []
            for i in range(20):
                ts, state = w.step(state, jnp.array(i))
                obs_collected.append(ts.observation)
            return jnp.stack(obs_collected)

        out1 = run()
        out2 = run()
        chex.assert_trees_all_close(out1, out2)


class TestSentinel:
    def test_legal_nonzero_sentinel_fills_hidden_channels(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0, noise_std=0.0)
        mask = jnp.array([True, False, True, False])
        wrapper = PartialObservationWrapper(
            inner, mode=MaskMode.FIXED, fixed_mask=mask, sentinel=-1.0
        )
        timestep, _ = wrapper.step(wrapper.init(jr.key(0)), jnp.array(0))
        assert float(timestep.observation[1]) == -1.0
        assert float(timestep.observation[3]) == -1.0
        assert math.isfinite(float(timestep.observation[0]))
        assert math.isfinite(float(timestep.observation[2]))

    @pytest.mark.parametrize("sentinel", [float("nan"), float("inf"), float("-inf"), True])
    def test_rejects_non_finite_or_bool_sentinel(self, sentinel: object) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        mask = jnp.array([True, False, True, False])
        with pytest.raises(ValueError, match="sentinel"):
            PartialObservationWrapper(
                inner, mode=MaskMode.FIXED, fixed_mask=mask, sentinel=sentinel
            )

    def test_rejects_non_real_sentinel(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        mask = jnp.array([True, False, True, False])
        with pytest.raises(ValueError, match="sentinel"):
            PartialObservationWrapper(
                inner,
                mode=MaskMode.FIXED,
                fixed_mask=mask,
                sentinel="0.0",  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        "sentinel",
        [
            1e-50,
            -1e-50,
            Fraction(1, 1 << 150),
            Fraction(-1, 1 << 200),
        ],
    )
    def test_rejects_nonzero_sentinel_narrowing_to_float32_zero(
        self, sentinel: object
    ) -> None:
        """A nonzero sentinel must not execute as the default zero fill.

        ``step`` casts the sentinel to float32, so magnitudes at or below
        the ``2**-150`` midpoint under the smallest float32 subnormal
        narrow to signed zero; the ``Fraction`` case sits exactly on that
        ties-to-even midpoint.
        """
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        mask = jnp.array([True, False, True, False])
        with pytest.raises(ValueError, match="narrows to float32 zero"):
            PartialObservationWrapper(
                inner,
                mode=MaskMode.FIXED,
                fixed_mask=mask,
                sentinel=sentinel,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        ("sentinel", "expected"),
        [
            (0.0, 0.0),
            (2.0**-149, 2.0**-149),
            (Fraction(3, 1 << 151), 2.0**-149),
        ],
    )
    def test_accepts_zero_and_nearest_nonzero_sentinel(
        self, sentinel: object, expected: float
    ) -> None:
        """Exact zero and the smallest surviving float32 sentinel stay legal."""
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0, noise_std=0.0)
        mask = jnp.array([True, False, True, False])
        wrapper = PartialObservationWrapper(
            inner,
            mode=MaskMode.FIXED,
            fixed_mask=mask,
            sentinel=sentinel,  # type: ignore[arg-type]
        )
        timestep, _ = wrapper.step(wrapper.init(jr.key(0)), jnp.array(0))
        assert float(timestep.observation[1]) == expected
        assert float(timestep.observation[3]) == expected


class TestStepContracts:
    def test_feature_dim_is_frozen_at_construction(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0, noise_std=0.0)
        wrapper = PartialObservationWrapper(
            inner, mode=MaskMode.RANDOM, mask_prob=0.5
        )
        state = wrapper.init(jr.key(0))
        object.__setattr__(inner, "_feature_dim", 1)
        assert wrapper.feature_dim == 4
        # Restore inner._feature_dim for inner.step while checking wrapper.feature_dim
        object.__setattr__(inner, "_feature_dim", 4)
        ts, _ = wrapper.step(state, jnp.array(0, dtype=jnp.int32))
        assert ts.observation.shape == (4,)

    def test_step_rejects_invalid_state_key_and_period_index(self) -> None:
        inner = RandomWalkStream(feature_dim=4, drift_rate=0.0)
        mask = jnp.array([True, False, True, False])
        wrapper = PartialObservationWrapper(
            inner, mode=MaskMode.FIXED, fixed_mask=mask
        )
        state = wrapper.init(jr.key(0))

        with pytest.raises(ValueError, match="PartialObservationState"):
            wrapper.step(object(), jnp.array(0, dtype=jnp.int32))  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="typed scalar threefry2x32"):
            wrapper.step(
                state.replace(key=jr.PRNGKey(0)),  # type: ignore[attr-defined]
                jnp.array(0, dtype=jnp.int32),
            )

        with pytest.raises(ValueError, match="period_index"):
            wrapper.step(
                state.replace(  # type: ignore[attr-defined]
                    period_index=jnp.array([0, 1], dtype=jnp.int32)
                ),
                jnp.array(0, dtype=jnp.int32),
            )

        with pytest.raises(ValueError, match="period_index"):
            wrapper.step(
                state.replace(  # type: ignore[attr-defined]
                    period_index=jnp.array(0.0, dtype=jnp.float32)
                ),
                jnp.array(0, dtype=jnp.int32),
            )

    def test_step_rejects_broadcastable_wrong_shape_inner_observation(self) -> None:
        from alberta_framework.core.types import TimeStep

        class BadInnerStream:
            feature_dim = 4

            def init(self, key: jax.Array) -> jax.Array:
                return key

            def step(
                self, state: jax.Array, idx: jax.Array
            ) -> tuple[TimeStep, jax.Array]:
                return (
                    TimeStep(  # type: ignore[call-arg]
                        observation=jnp.array([1.0], dtype=jnp.float32),
                        target=jnp.array([0.0], dtype=jnp.float32),
                    ),
                    state,
                )

        wrapper = PartialObservationWrapper(
            BadInnerStream(),
            mode=MaskMode.FIXED,
            fixed_mask=jnp.array([True, False, True, False]),
        )
        state = wrapper.init(jr.key(0))
        with pytest.raises(ValueError, match="observation"):
            wrapper.step(state, jnp.array(0, dtype=jnp.int32))
