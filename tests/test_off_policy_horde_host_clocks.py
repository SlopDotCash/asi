"""Single-step off-policy Horde updates must preserve exact host clocks.

The scan loop (``run_off_policy_horde_learning_loop``) already restores
the incoming Python-float ``birth_timestamp``/``uptime_s`` after the
traced scan; the single-step ``update`` entry points did not, narrowing
both clocks to float32 on every host call.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from alberta_framework.core.off_policy_horde import OffPolicyHordeLearner
from alberta_framework.core.optimizers import LMS
from alberta_framework.core.types import DemonType, GVFSpec, create_horde_spec

BIRTH = 1700000000.125  # float32 rounds this to 1700000000.0
UPTIME = 2**24 + 0.25  # float32 rounds this to 16777216.0


def _learner() -> OffPolicyHordeLearner:
    demons = tuple(
        GVFSpec(
            name=f"demon_{i}",
            demon_type=DemonType.PREDICTION,
            gamma=gamma,
            lamda=0.0,
            cumulant_index=i,
        )
        for i, gamma in enumerate((0.0, 0.8))
    )
    return OffPolicyHordeLearner(
        create_horde_spec(demons),
        hidden_sizes=(6,),
        optimizer=LMS(step_size=0.01),
        ratio_clip=1.5,
    )


def _inputs():
    return (
        jnp.array([0.2, -0.1, 0.4, 0.3], dtype=jnp.float32),
        jnp.array([1.0, -0.5], dtype=jnp.float32),
        jnp.array([0.0, 0.1, 0.2, -0.3], dtype=jnp.float32),
        jnp.array([2.0, 0.5], dtype=jnp.float32),
    )


def test_update_preserves_host_clocks() -> None:
    learner = _learner()
    state = learner.init(4, jax.random.key(1))
    state = state.replace(birth_timestamp=BIRTH, uptime_s=UPTIME)
    obs, cum, nobs, rhos = _inputs()

    result = learner.update(state, obs, cum, nobs, rhos)
    clocks = result.state

    assert type(clocks.birth_timestamp) is float
    assert clocks.birth_timestamp == BIRTH
    assert type(clocks.uptime_s) is float
    assert clocks.uptime_s == UPTIME


def test_update_with_probabilities_preserves_host_clocks() -> None:
    learner = _learner()
    state = learner.init(4, jax.random.key(1))
    state = state.replace(birth_timestamp=BIRTH, uptime_s=UPTIME)
    obs, cum, nobs, _rhos = _inputs()

    result = learner.update_with_probabilities(
        state,
        obs,
        cum,
        nobs,
        jnp.array([0.9, 0.9], dtype=jnp.float32),
        jnp.array([0.5, 0.5], dtype=jnp.float32),
    )
    clocks = result.state

    assert type(clocks.birth_timestamp) is float
    assert clocks.birth_timestamp == BIRTH
    assert type(clocks.uptime_s) is float
    assert clocks.uptime_s == UPTIME


def test_update_with_ratios_and_discounts_preserves_host_clocks() -> None:
    learner = _learner()
    state = learner.init(4, jax.random.key(1))
    state = state.replace(birth_timestamp=BIRTH, uptime_s=UPTIME)
    obs, cum, nobs, rhos = _inputs()

    result = learner.update_with_ratios_and_discounts(
        state, obs, cum, nobs, rhos, jnp.array([0.0, 0.8], dtype=jnp.float32)
    )
    clocks = result.state

    assert type(clocks.birth_timestamp) is float
    assert clocks.birth_timestamp == BIRTH
    assert type(clocks.uptime_s) is float
    assert clocks.uptime_s == UPTIME
