"""Agent-level numeric gates for Horde actor-critic agents.

The config dataclasses validate their fields, but the agents re-check them
at construction (callers may pass a mutated or duck-typed config). Those
re-checks used bare ``<= 0`` comparisons, which NaN and infinity pass, and
accepted bool/float action counts and head indices.
"""

from __future__ import annotations

import math
import types

import pytest

from alberta_framework.core.horde_actor_critic import (
    HordeActorCriticAgent,
    NonlinearHordeActorCriticAgent,
    NonlinearQHordeActorCriticAgent,
    QHordeActorCriticAgent,
)
from alberta_framework.core.types import DemonType

pytestmark = pytest.mark.unit


def _critic(demon_type: DemonType, n: int = 2):
    demons = [types.SimpleNamespace(demon_type=demon_type, gamma=0.0) for _ in range(n)]
    return types.SimpleNamespace(
        n_demons=n,
        horde_spec=types.SimpleNamespace(demons=demons),
    )


def _config(**overrides):
    fields = {
        "n_actions": 2,
        "gamma": 0.9,
        "temperature": 1.0,
        "actor_epsilon": 0.0,
        "actor_td_error_normalizer_decay": None,
        "actor_td_error_clip": None,
        "actor_gradient_clip_norm": None,
        "value_head_index": 0,
        "critic_target": "expected_sarsa",
        "actor_update": "td_error",
    }
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


_AGENTS = [
    (QHordeActorCriticAgent, DemonType.CONTROL),
    (HordeActorCriticAgent, DemonType.PREDICTION),
    (NonlinearHordeActorCriticAgent, DemonType.PREDICTION),
    (NonlinearQHordeActorCriticAgent, DemonType.CONTROL),
]


@pytest.mark.parametrize(("agent_cls", "demon_type"), _AGENTS)
def test_benign_config_constructs(agent_cls, demon_type) -> None:
    assert agent_cls(_config(), _critic(demon_type)) is not None  # type: ignore[arg-type]


@pytest.mark.parametrize(("agent_cls", "demon_type"), _AGENTS)
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", math.nan),
        ("temperature", math.inf),
        ("temperature", True),
        ("actor_td_error_clip", math.nan),
        ("actor_td_error_clip", math.inf),
        ("n_actions", True),
        ("n_actions", 2.5),
    ],
)
def test_nonfinite_or_noninteger_fields_rejected(agent_cls, demon_type, field, value) -> None:
    with pytest.raises(ValueError, match=field):
        agent_cls(_config(**{field: value}), _critic(demon_type))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "agent_cls", [HordeActorCriticAgent, NonlinearHordeActorCriticAgent]
)
@pytest.mark.parametrize("value", [True, 1.0])
def test_float_or_bool_value_head_index_rejected(agent_cls, value) -> None:
    with pytest.raises(ValueError, match="value_head_index"):
        agent_cls(  # type: ignore[arg-type]
            _config(value_head_index=value), _critic(DemonType.PREDICTION)
        )
