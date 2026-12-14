"""IAAgent.scan must preserve base learner host clocks, like update does."""

import jax
import jax.numpy as jnp
import jax.random as jr

from alberta_framework.steps.step12 import (
    Step12IAConfig,
    init_step12_state,
    make_step12_ia_agent,
)

_BIRTH = 1_700_000_000.125
_UPTIME = 16_777_216.25


def test_ia_agent_scan_preserves_host_clocks() -> None:
    agent = make_step12_ia_agent(
        Step12IAConfig(observation_dim=2, n_primitive_actions=2)
    )
    state = init_step12_state(
        agent,
        key=jr.key(0),
        initial_observation=jnp.zeros(2, dtype=jnp.float32),
    )
    state = state.replace(  # type: ignore[attr-defined]
        cortex_state=state.cortex_state.replace(  # type: ignore[attr-defined]
            stomp_state=state.cortex_state.stomp_state.replace(  # type: ignore[attr-defined]
                base_learner_state=state.cortex_state.stomp_state.base_learner_state.replace(  # type: ignore[attr-defined]
                    birth_timestamp=_BIRTH,
                    uptime_s=_UPTIME,
                )
            )
        )
    )
    result = agent.scan(
        state,
        jnp.zeros((2, 2), dtype=jnp.float32),
        jnp.ones(2, dtype=jnp.float32),
        jnp.ones((2, 2), dtype=jnp.float32),
    )
    jax.block_until_ready(result)
    learner = result.state.cortex_state.stomp_state.base_learner_state
    assert type(learner.birth_timestamp) is float
    assert type(learner.uptime_s) is float
    assert learner.birth_timestamp == _BIRTH
    assert learner.uptime_s == _UPTIME
