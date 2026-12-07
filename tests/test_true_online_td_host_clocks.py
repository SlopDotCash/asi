"""Single-step True Online TD updates must preserve exact host clocks.

The scan loop (``run_true_online_td_loop``) already restores the incoming
Python-float ``birth_timestamp``/``uptime_s`` after the traced scan; the
single-step ``update`` entry point did not, narrowing both clocks to
float32 on every host call.
"""

from __future__ import annotations

import jax.numpy as jnp

from alberta_framework.core.learners import TrueOnlineTDLearner

BIRTH = 1700000000.125  # float32 rounds this to 1700000000.0
UPTIME = 2**24 + 0.25  # float32 rounds this to 16777216.0


def _learner() -> TrueOnlineTDLearner:
    return TrueOnlineTDLearner(step_size=0.1, trace_decay=0.5)


def test_update_preserves_host_clocks() -> None:
    learner = _learner()
    state = learner.init(4).replace(birth_timestamp=BIRTH, uptime_s=UPTIME)
    obs = jnp.array([0.2, -0.1, 0.4, 0.3], dtype=jnp.float32)
    nobs = jnp.array([0.0, 0.1, 0.2, -0.3], dtype=jnp.float32)

    result = learner.update(
        state,
        obs,
        jnp.asarray(1.0, dtype=jnp.float32),
        nobs,
        jnp.asarray(0.9, dtype=jnp.float32),
    )
    clocks = result.state

    assert type(clocks.birth_timestamp) is float
    assert clocks.birth_timestamp == BIRTH
    assert type(clocks.uptime_s) is float
    assert clocks.uptime_s == UPTIME


def test_update_preserves_host_clocks_when_rejected() -> None:
    """A rejected (held) update must keep the exact incoming clocks too."""
    learner = _learner()
    state = learner.init(4).replace(birth_timestamp=BIRTH, uptime_s=UPTIME)
    obs = jnp.array([0.0, 1.0, 0.0, 0.0], dtype=jnp.float32)
    nobs = jnp.zeros(4, dtype=jnp.float32)

    result = learner.update(
        state,
        obs,
        jnp.asarray(float("inf"), dtype=jnp.float32),
        nobs,
        jnp.asarray(0.9, dtype=jnp.float32),
    )

    assert not bool(result.update_applied)
    assert type(result.state.birth_timestamp) is float
    assert result.state.birth_timestamp == BIRTH
    assert type(result.state.uptime_s) is float
    assert result.state.uptime_s == UPTIME
