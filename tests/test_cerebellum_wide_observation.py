import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.core.intelligence_amplification import (
    ExoCerebellumAgent,
    ExoCerebellumConfig,
)


def _agent() -> ExoCerebellumAgent:
    return ExoCerebellumAgent(ExoCerebellumConfig(n_demons=1, obs_dim=1))


def test_wide_observation_is_rejected_instead_of_narrowed_to_zero() -> None:
    agent = _agent()
    state = agent.init()
    wide = np.asarray([1e-50], dtype=np.float64)
    next_obs = jnp.asarray([1.0], dtype=jnp.float32)
    with pytest.raises(TypeError, match="float32"):
        agent.update_result(state, wide, next_obs)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="float32"):
        agent.predict(state, wide)  # type: ignore[arg-type]


def test_float32_observation_still_updates() -> None:
    agent = _agent()
    state = agent.init()
    result = agent.update_result(
        state,
        jnp.asarray([0.5], dtype=jnp.float32),
        jnp.asarray([1.0], dtype=jnp.float32),
    )
    assert bool(result.update_applied)
    assert int(result.state.step_count) == 1
