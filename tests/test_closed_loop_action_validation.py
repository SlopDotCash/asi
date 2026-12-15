"""Out-of-contract actions must not be silently clipped into valid ones."""

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.streams import RiverSwimMDP, SwitchingTwoStateMDP


@pytest.mark.parametrize("action", [2, -1, 0.9, True, jnp.array(2), jnp.array([1])])
def test_switching_two_state_rejects_invalid_action(action):
    env = SwitchingTwoStateMDP()
    state = env.init(jr.key(0))
    with pytest.raises(ValueError, match="action must"):
        env.step(state, action, jr.key(1))


@pytest.mark.parametrize("action", [2, -5, 1.0, False, jnp.array(-1, dtype=jnp.int32)])
def test_riverswim_rejects_invalid_action(action):
    env = RiverSwimMDP()
    state = env.init(jr.key(0))
    with pytest.raises(ValueError, match="action must"):
        env.step(state, action, jr.key(1))


def test_valid_actions_still_step():
    env = SwitchingTwoStateMDP()
    state = env.init(jr.key(0))
    _obs, _reward, new_state = env.step(state, 1, jr.key(1))
    assert int(new_state.state_index) == 1
    _obs, _reward, new_state = env.step(new_state, jnp.array(0, dtype=jnp.int32), jr.key(2))
    assert int(new_state.state_index) == 0
