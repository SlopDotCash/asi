"""Direct STOMPAgent.update / OaKAgent.update must preserve base learner host clocks.

The Step 10/11 facades and the scan paths already restore the exact
Python-float ``birth_timestamp``/``uptime_s``; the core single-step updates
traced them through ``jax.jit`` (STOMP) and ``jax.lax.cond`` (OaK adoption)
and narrowed them to float32 arrays, losing sub-second precision
(1700000000.125 -> 1700000000.0, 16777216.25 -> 16777216.0).
"""

import jax
import jax.numpy as jnp
import jax.random as jr

from alberta_framework.steps.step10 import (
    init_step10_state,
    make_step10_stomp_agent,
)
from alberta_framework.steps.step11 import (
    Step11OaKConfig,
    init_step11_state,
    make_step11_oak_agent,
)

_BIRTH = 1_700_000_000.125
_UPTIME = float(2**24) + 0.25


def test_stomp_single_step_update_preserves_exact_host_clocks() -> None:
    agent = make_step10_stomp_agent()
    obs_dim = agent.config.observation_dim
    state = init_step10_state(
        agent,
        key=jr.key(0),
        initial_observation=jnp.zeros(obs_dim, dtype=jnp.float32),
    )
    state = state.replace(
        base_learner_state=state.base_learner_state.replace(
            birth_timestamp=_BIRTH,
            uptime_s=_UPTIME,
        )
    )
    result = agent.update(
        state,
        jnp.float32(1.0),
        jnp.ones(obs_dim, dtype=jnp.float32),
    )
    jax.block_until_ready(result)
    assert bool(result.update_applied)
    learner = result.state.base_learner_state
    assert type(learner.birth_timestamp) is float
    assert learner.birth_timestamp == _BIRTH
    assert type(learner.uptime_s) is float
    assert learner.uptime_s == _UPTIME


def test_oak_single_step_update_preserves_exact_host_clocks() -> None:
    agent = make_step11_oak_agent(Step11OaKConfig(observation_dim=2, n_primitive_actions=2))
    state = init_step11_state(
        agent,
        key=jr.key(0),
        initial_observation=jnp.zeros(2, dtype=jnp.float32),
    )
    state = state.replace(
        stomp_state=state.stomp_state.replace(
            base_learner_state=state.stomp_state.base_learner_state.replace(
                birth_timestamp=_BIRTH,
                uptime_s=_UPTIME,
            )
        )
    )
    result = agent.update(
        state,
        jnp.float32(1.0),
        jnp.ones(2, dtype=jnp.float32),
    )
    jax.block_until_ready(result)
    assert bool(result.update_applied)
    learner = result.state.stomp_state.base_learner_state
    assert type(learner.birth_timestamp) is float
    assert learner.birth_timestamp == _BIRTH
    assert type(learner.uptime_s) is float
    assert learner.uptime_s == _UPTIME
