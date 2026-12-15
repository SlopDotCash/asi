"""Abrupt-change schedule must survive step_count saturation at int32 max.

The change decision was step_count % change_interval on a saturating
counter pinned at INT32_MAX (odd): interval 2 then never changes again.
"""

import jax.numpy as jnp
import jax.random as jr

from alberta_framework.streams.synthetic import AbruptChangeStream

_INT32_MAX = 2**31 - 1


def test_abrupt_schedule_keeps_changing_after_counter_saturation():
    stream = AbruptChangeStream(feature_dim=3, change_interval=2, noise_std=0.0)
    state = stream.init(jr.key(0)).replace(
        step_count=jnp.asarray(_INT32_MAX, dtype=jnp.int32),
        change_phase=jnp.asarray(0, dtype=jnp.int32),
    )
    weights = [state.true_weights]
    for _ in range(3):
        _, state = stream.step(state, jnp.asarray(0, dtype=jnp.int32))
        weights.append(state.true_weights)
    assert int(state.step_count) == _INT32_MAX
    # Phase 0 changes, phase 1 does not, phase 0 changes again.
    assert not bool(jnp.allclose(weights[1], weights[0]))
    assert bool(jnp.allclose(weights[2], weights[1]))
    assert not bool(jnp.allclose(weights[3], weights[2]))


def test_abrupt_schedule_unchanged_before_saturation():
    stream = AbruptChangeStream(feature_dim=3, change_interval=2, noise_std=0.0)
    state = stream.init(jr.key(1))
    seen = [state.true_weights]
    for _ in range(3):
        _, state = stream.step(state, jnp.asarray(0, dtype=jnp.int32))
        seen.append(state.true_weights)
    # Steps run at step_count 0, 1, 2: no change at 0 or 1, change at 2.
    assert bool(jnp.allclose(seen[1], seen[0]))
    assert bool(jnp.allclose(seen[2], seen[1]))
    assert not bool(jnp.allclose(seen[3], seen[2]))
