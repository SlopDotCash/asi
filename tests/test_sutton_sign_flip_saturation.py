"""Sutton sign-flip schedule must survive step_count saturation at int32 max.

The flip decision was ``step_count % change_interval`` on a saturating
counter pinned at INT32_MAX (odd): with the default even interval of 20
no sign ever flips again, and with ``change_interval == INT32_MAX`` a
sign flips on every step instead of once per interval.
"""

import jax.numpy as jnp
import jax.random as jr

from alberta_framework.streams.synthetic import SuttonExperiment1Stream

_INT32_MAX = 2**31 - 1


def test_sutton_schedule_keeps_flipping_after_counter_saturation():
    stream = SuttonExperiment1Stream(
        num_relevant=5, num_irrelevant=3, change_interval=2
    )
    state = stream.init(jr.key(0)).replace(
        step_count=jnp.asarray(_INT32_MAX, dtype=jnp.int32),
        change_phase=jnp.asarray(0, dtype=jnp.int32),
    )
    signs = [state.signs]
    phases = []
    for _ in range(3):
        _, state = stream.step(state, jnp.asarray(0, dtype=jnp.int32))
        signs.append(state.signs)
        phases.append(int(state.change_phase))
    assert int(state.step_count) == _INT32_MAX
    # Phase 0 flips, phase 1 does not, phase 0 flips again.
    assert not bool(jnp.array_equal(signs[1], signs[0]))
    assert bool(jnp.array_equal(signs[2], signs[1]))
    assert not bool(jnp.array_equal(signs[3], signs[2]))
    assert phases == [1, 0, 1]


def test_sutton_schedule_unchanged_before_saturation():
    stream = SuttonExperiment1Stream(
        num_relevant=5, num_irrelevant=3, change_interval=2
    )
    state = stream.init(jr.key(1))
    seen = [state.signs]
    for _ in range(3):
        _, state = stream.step(state, jnp.asarray(0, dtype=jnp.int32))
        seen.append(state.signs)
    # Steps run at step_count 0, 1, 2: no flip at 0 or 1, flip at 2.
    assert bool(jnp.array_equal(seen[1], seen[0]))
    assert bool(jnp.array_equal(seen[2], seen[1]))
    assert not bool(jnp.array_equal(seen[3], seen[2]))
