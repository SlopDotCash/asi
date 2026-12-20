"""The standardized Gaussian score must survive a subtraction overflow.

``sample - prev_mean`` leaves float32 when the two have opposite signs near
the float32 ceiling, even when a large ``sigma`` keeps the standardized
score and both scores derived from it representable. The update must apply
with the recovered scores; a score whose square is genuinely outside
float32 must still roll the transition back.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from alberta_framework.core.actor_critic import (
    ContinuousActorCriticAgent,
    ContinuousActorCriticConfig,
)


def _agent(log_sigma: float) -> ContinuousActorCriticAgent:
    return ContinuousActorCriticAgent(
        ContinuousActorCriticConfig(
            action_dim=1,
            actor_step_size=0.01,
            critic_step_size=0.0,
            actor_lamda=0.0,
            critic_lamda=0.0,
            log_sigma_init=log_sigma,
            log_sigma_min=-5.0,
            log_sigma_max=50.0,
        )
    )


def _ceiling_state(agent: ContinuousActorCriticAgent):  # type: ignore[no-untyped-def]
    obs = jnp.zeros(1, dtype=jnp.float32)
    state = agent.init(feature_dim=1, key=jr.key(7))
    return state.replace(  # type: ignore[attr-defined]
        mean_bias=jnp.array([-3e38], dtype=jnp.float32),
        last_observation=obs,
        last_action=jnp.array([1.0], dtype=jnp.float32),
        last_sample=jnp.array([3e38], dtype=jnp.float32),
    )


def test_overflowing_sample_mean_subtraction_keeps_the_gaussian_scores() -> None:
    agent = _agent(50.0)
    state = _ceiling_state(agent)
    _, sigma = agent.policy_params(state, state.last_observation)
    # Exact scores in float64: the float32 subtraction 3e38 - (-3e38) is inf,
    # but z = 6e38 / sigma and both derived scores are representable.
    z = (3e38 - (-3e38)) / float(sigma[0])
    result = jax.jit(agent.update)(
        state, jnp.array(1.0, dtype=jnp.float32), jnp.zeros(1, dtype=jnp.float32)
    )

    assert bool(result.update_applied)
    np.testing.assert_allclose(result.state.mean_trace_bias, [z / float(sigma[0])], rtol=1e-5)
    np.testing.assert_allclose(result.state.log_sigma_trace, [z * z - 1.0], rtol=1e-5)
    # The huge log-sigma step is clipped to the configured ceiling.
    np.testing.assert_allclose(result.state.log_sigma, [50.0], rtol=1e-6)


def test_genuinely_unrepresentable_score_still_rolls_back() -> None:
    # sigma = exp(2): z ~= 8.1e37 is representable, but z**2 is not, so the
    # log-sigma score is genuinely outside float32 and the transition must
    # still be rejected whole.
    agent = _agent(2.0)
    state = _ceiling_state(agent)
    result = jax.jit(agent.update)(
        state, jnp.array(1.0, dtype=jnp.float32), jnp.zeros(1, dtype=jnp.float32)
    )

    assert not bool(result.update_applied)
    np.testing.assert_array_equal(result.state.mean_bias, state.mean_bias)
    np.testing.assert_array_equal(result.state.log_sigma, state.log_sigma)
    np.testing.assert_array_equal(result.state.log_sigma_trace, state.log_sigma_trace)
