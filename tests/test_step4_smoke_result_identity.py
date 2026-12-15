"""Step 4 smoke results must gate config identity like sibling steps.

Steps 1/5/6/7/9/10/11/12 smoke results require an exact config type and an
exact config dictionary in ``__post_init__``; ``Step4SmokeResult`` validated
neither ``config`` nor ``agent_config``, so ``config=object()`` was credited
and ``to_dict()`` later leaked ``AttributeError`` from
``self.config.to_dict()`` instead of the documented refusal.
"""

from __future__ import annotations

import pytest

from alberta_framework.steps.step4 import Step4SARSAConfig, Step4SmokeResult

pytestmark = pytest.mark.unit


def _legal(**overrides: object) -> Step4SmokeResult:
    payload: dict[str, object] = {
        "config": Step4SARSAConfig(),
        "steps": 4,
        "seed": 0,
        "q_values_shape": (4, 2),
        "td_errors_shape": (4,),
        "actions_shape": (4,),
        "finite": True,
        "agent_config": {},
    }
    payload.update(overrides)
    return Step4SmokeResult(**payload)  # type: ignore[arg-type]


def test_smoke_result_refuses_non_config_identities() -> None:
    with pytest.raises(TypeError, match="exact Step4SARSAConfig"):
        _legal(config=object())
    with pytest.raises(TypeError, match="exact Step4SARSAConfig"):
        _legal(config=None)
    with pytest.raises(TypeError, match="exact dictionary"):
        _legal(agent_config=[])


def test_smoke_result_keeps_legal_records() -> None:
    legal = _legal()
    assert legal.steps == 4
    assert legal.to_dict()["config"] == Step4SARSAConfig().to_dict()
    assert legal.to_dict()["q_values_shape"] == [4, 2]
