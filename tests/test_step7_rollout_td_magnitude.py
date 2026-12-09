"""Learned search-control utility must not cancel opposite-sign TD errors.

The module contract defines the ``learned`` utility as an EMA of the
imagined rollout's ``|TD|`` (and ``prioritized`` propagation as
``|TD| / (1 + d)``).  For a multi-step rollout the signal fed to both was
the *signed* sum of the per-step TD errors, with the absolute value taken
afterwards, so a rollout whose TD errors are e.g. +0.54 and -0.26 scored
|0.28| instead of 0.80 — large backups that happen to cancel looked
uninformative.
"""

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.steps.step6 import Step6DifferentialSARSAConfig
from alberta_framework.steps.step7 import (
    Step7DynaConfig,
    init_step7_state,
    make_step7_components,
    step7_update,
)
from alberta_framework.steps.step8 import Step8WorldModelConfig


def test_learned_utility_uses_sum_of_absolute_td_errors() -> None:
    config = Step7DynaConfig(
        control=Step6DifferentialSARSAConfig(
            n_actions=2,
            q_step_size=0.1,
            average_reward_step_size=0.0,
            epsilon_start=0.0,
            epsilon_end=0.0,
        ),
        world_model=Step8WorldModelConfig(
            observation_dim=2,
            n_actions=2,
            hidden_sizes=(),
            sparsity=0.0,
        ),
        planning_steps=1,
        planning_rollout_depth=2,
        planning_warmup_steps=0,
        planning_strategy="learned",
        planning_utility_step_size=1.0,
    )
    agent, model = make_step7_components(config)
    state = init_step7_state(
        agent,
        model,
        key=jr.key(19),
        initial_observation=jnp.array([1.0, 0.0], dtype=jnp.float32),
    )
    state = state.replace(  # type: ignore[attr-defined]
        memory_observations=state.memory_observations.at[:3].set(
            jnp.array(
                [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
                dtype=jnp.float32,
            )
        ),
        memory_actions=state.memory_actions.at[:3].set(
            jnp.array([0, 0, 1], dtype=jnp.int32)
        ),
        memory_rewards=state.memory_rewards.at[:3].set(
            jnp.zeros(3, dtype=jnp.float32)
        ),
        memory_next_observations=state.memory_next_observations.at[:3].set(
            jnp.array(
                [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
                dtype=jnp.float32,
            )
        ),
        memory_priorities=state.memory_priorities.at[:3].set(
            jnp.array([0.1, 0.2, 0.3], dtype=jnp.float32)
        ),
        memory_utilities=state.memory_utilities.at[:3].set(
            jnp.array([0.1, 5.0, 0.3], dtype=jnp.float32)
        ),
        memory_count=jnp.array(3, dtype=jnp.int32),
        memory_position=jnp.array(2, dtype=jnp.int32),
        world_model_state=state.world_model_state.replace(  # type: ignore[attr-defined]
            step_count=jnp.array(10, dtype=jnp.int32),
        ),
    )

    result = step7_update(
        config,
        agent,
        model,
        state,
        jnp.array(2.0, dtype=jnp.float32),
        jnp.array([2.0, 0.0], dtype=jnp.float32),
    )

    assert int(result.planning_anchor_indices[0]) == 1
    assert bool(result.planning_accepted[0])
    # The reported planning TD error stays the signed rollout sum
    # (+0.540 + -0.257 = +0.283); with utility step size 1.0 the stored
    # utility is the rollout magnitude sum |TD| = 0.797, not |0.283|.
    signed_sum = float(result.planning_td_errors[0])
    utility = float(result.state.memory_utilities[1])
    assert signed_sum == pytest.approx(0.282756, rel=1e-5)
    assert utility == pytest.approx(0.797203, rel=1e-5)
    assert utility > abs(signed_sum) + 0.4
