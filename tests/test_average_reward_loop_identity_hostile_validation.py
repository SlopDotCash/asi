"""Hostile learner/state identities for average-reward array runners."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.core import average_reward as ar

OBS = jnp.zeros((2, 3), dtype=jnp.float32)
REW = jnp.zeros((2,), dtype=jnp.float32)
CUM = jnp.zeros((2, 2), dtype=jnp.float32)

CALLS = [
    (ar.run_differential_td_from_arrays, (OBS, REW, OBS), "learner", "DifferentialTDLearner"),
    (
        ar.run_differential_gtd_from_arrays,
        (OBS, REW, OBS, REW),
        "learner",
        "DifferentialGTDLearner",
    ),
    (
        ar.run_average_reward_horde_from_arrays,
        (OBS, CUM, OBS),
        "learner",
        "AverageRewardHordeLearner",
    ),
    (
        ar.run_average_reward_horde_actor_critic_from_arrays,
        (REW, OBS),
        "agent",
        "AverageRewardHordeActorCriticAgent",
    ),
    (ar.run_differential_sarsa_from_arrays, (REW, OBS), "agent", "DifferentialSARSAAgent"),
]

LEARNERS = [
    (ar.run_differential_td_from_arrays, ar.DifferentialTDLearner(), (OBS, REW, OBS),
     "DifferentialTDState"),
    (ar.run_differential_gtd_from_arrays, ar.DifferentialGTDLearner(), (OBS, REW, OBS, REW),
     "DifferentialGTDState"),
    (ar.run_average_reward_horde_from_arrays, ar.AverageRewardHordeLearner(2), (OBS, CUM, OBS),
     "AverageRewardHordeState"),
    (
        ar.run_average_reward_horde_actor_critic_from_arrays,
        ar.AverageRewardHordeActorCriticAgent(ar.AverageRewardHordeActorCriticConfig(n_actions=2)),
        (REW, OBS),
        "AverageRewardHordeActorCriticState",
    ),
    (
        ar.run_differential_sarsa_from_arrays,
        ar.DifferentialSARSAAgent(ar.DifferentialSARSAConfig(n_actions=2)),
        (REW, OBS),
        "DifferentialSARSAState",
    ),
]


@pytest.mark.parametrize(("fn", "rest", "name", "cls"), CALLS)
@pytest.mark.parametrize("hostile", [None, 5, "learner", {}, [], False])
def test_runner_rejects_hostile_learner_identity(fn, rest, name, cls, hostile) -> None:
    with pytest.raises(TypeError, match=rf"{name} must be an exact {cls}"):
        fn(hostile, None, *rest)


@pytest.mark.parametrize(("fn", "learner", "rest", "state_cls"), LEARNERS)
@pytest.mark.parametrize("hostile", [None, 5, "state", {}, []])
def test_runner_rejects_hostile_state_identity(fn, learner, rest, state_cls, hostile) -> None:
    with pytest.raises(TypeError, match=rf"state must be an exact {state_cls}"):
        fn(learner, hostile, *rest)


def test_valid_differential_td_runner_still_runs() -> None:
    learner = ar.DifferentialTDLearner(ar.DifferentialTDConfig(trace_decay=0.2))
    result = ar.run_differential_td_from_arrays(learner, learner.init(3), OBS, REW, OBS)
    assert int(result.state.step_count) == 2
