"""Step 8 smoke results must gate config identity like sibling steps.

Steps 1/5/6/7/9/10/11/12 smoke results require an exact config type and an
exact config dictionary in ``__post_init__``; ``Step8SmokeResult`` validated
neither ``config`` nor ``model_config``, so ``config=object()`` was credited
and ``to_dict()`` later leaked ``AttributeError`` from
``self.config.to_dict()`` instead of the documented refusal.
"""

from __future__ import annotations

import pytest

from alberta_framework.steps.step8 import Step8SmokeResult, Step8WorldModelConfig

pytestmark = pytest.mark.unit


def _legal(**overrides: object) -> Step8SmokeResult:
    payload: dict[str, object] = {
        "config": Step8WorldModelConfig(),
        "steps": 4,
        "seed": 0,
        "reward_predictions_shape": (4, 1),
        "next_observation_predictions_shape": (4, 2),
        "reward_errors_shape": (4, 1),
        "next_observation_errors_shape": (4, 2),
        "finite": True,
        "model_config": {},
    }
    payload.update(overrides)
    return Step8SmokeResult(**payload)  # type: ignore[arg-type]


def test_smoke_result_refuses_non_config_identities() -> None:
    with pytest.raises(TypeError, match="exact Step8WorldModelConfig"):
        _legal(config=object())
    with pytest.raises(TypeError, match="exact Step8WorldModelConfig"):
        _legal(config=None)
    with pytest.raises(TypeError, match="exact dictionary"):
        _legal(model_config="probe")


def test_smoke_result_keeps_legal_records() -> None:
    legal = _legal()
    assert legal.steps == 4
    assert legal.to_dict()["config"] == Step8WorldModelConfig().to_dict()
    assert legal.to_dict()["reward_errors_shape"] == [4, 1]
