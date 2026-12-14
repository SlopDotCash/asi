"""Step 7 target-policy probability must use the core policy's exact ties.

``DifferentialSARSAAgent.select_action`` breaks ties with the exact mask
``q_values == maximum``.  The Step 7 importance-correction helper instead
used ``jnp.isclose`` with its default ``rtol=1e-5``, so a strictly
suboptimal action within that relative band was credited with a share of
the greedy probability mass the behavior policy never gives it.
"""

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.steps.step6 import Step6DifferentialSARSAConfig
from alberta_framework.steps.step7 import (
    Step7DynaConfig,
    _epsilon_greedy_action_probability,
    init_step7_state,
    make_step7_components,
)
from alberta_framework.steps.step8 import Step8WorldModelConfig


def _probabilities(q_bias: list[float], epsilon: float) -> list[float]:
    config = Step7DynaConfig(
        control=Step6DifferentialSARSAConfig(
            n_actions=2,
            epsilon_start=0.0,
            epsilon_end=0.0,
        ),
        world_model=Step8WorldModelConfig(
            observation_dim=2,
            n_actions=2,
            hidden_sizes=(),
            sparsity=0.0,
        ),
    )
    agent, model = make_step7_components(config)
    state = init_step7_state(
        agent,
        model,
        key=jr.key(0),
        initial_observation=jnp.zeros(2, dtype=jnp.float32),
    )
    control_state = state.control_state.replace(  # type: ignore[attr-defined]
        q_weights=jnp.zeros_like(state.control_state.q_weights),
        q_bias=jnp.array(q_bias, dtype=jnp.float32),
        epsilon=jnp.array(epsilon, dtype=jnp.float32),
    )
    return [
        float(
            _epsilon_greedy_action_probability(
                agent,
                control_state,
                jnp.zeros(2, dtype=jnp.float32),
                jnp.array(action, dtype=jnp.int32),
            )
        )
        for action in (0, 1)
    ]


def test_near_tie_is_not_a_greedy_tie() -> None:
    # Q = [1.0, 0.999999] with epsilon=0: the core policy always picks
    # action 0, so the target probabilities are exactly [1, 0] — not the
    # [0.5, 0.5] split the isclose band produced.
    assert _probabilities([1.0, 0.999999], 0.0) == [1.0, 0.0]


def test_large_q_near_tie_is_not_a_greedy_tie() -> None:
    # The default rtol scales with |Q|: at Q ~ 1000 the band is ~0.01 wide.
    assert _probabilities([1000.0, 999.995], 0.0) == [1.0, 0.0]


def test_exact_tie_still_splits_greedy_mass() -> None:
    assert _probabilities([1.0, 1.0], 0.0) == [0.5, 0.5]


def test_near_tie_keeps_only_exploration_mass() -> None:
    probabilities = _probabilities([1.0, 0.999999], 0.2)
    assert probabilities[0] == pytest.approx(0.2 / 2 + 0.8)
    assert probabilities[1] == pytest.approx(0.2 / 2)
