"""Hostile validation for Step6SmokeResult shape identities.

The differential SARSA scan always produces ``q_values`` with shape
``(steps, n_actions)`` and ``td_errors`` / ``average_rewards`` / ``actions``
with shape ``(steps,)`` (``DifferentialSARSAArrayResult``).  A smoke record
crediting any other shape describes a run the producer cannot emit, so the
record must refuse it, matching the Step5/Step7/Step11 smoke records.
"""

from __future__ import annotations

import pytest

from alberta_framework.steps.step6 import (
    Step6DifferentialSARSAConfig,
    Step6SmokeResult,
)


def _result(**overrides: object) -> Step6SmokeResult:
    payload: dict[str, object] = {
        "config": Step6DifferentialSARSAConfig(),
        "steps": 8,
        "seed": 0,
        "q_values_shape": (8, 2),
        "td_errors_shape": (8,),
        "average_rewards_shape": (8,),
        "actions_shape": (8,),
        "finite": True,
        "agent_config": {},
    }
    payload.update(overrides)
    return Step6SmokeResult(**payload)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "overrides",
    [
        {"q_values_shape": (8, 7)},
        {"q_values_shape": (8,)},
        {"q_values_shape": (8, 2, 3)},
        {"td_errors_shape": (8, 4)},
        {"average_rewards_shape": (8, 2)},
        {"actions_shape": (8, 9)},
    ],
)
def test_step6_smoke_result_rejects_shapes_the_scan_cannot_produce(
    overrides: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="must be exactly"):
        _result(**overrides)


def test_step6_smoke_result_accepts_canonical_shapes() -> None:
    result = _result()
    assert result.q_values_shape == (8, 2)

    three_actions = _result(
        config=Step6DifferentialSARSAConfig(n_actions=3),
        q_values_shape=(8, 3),
    )
    assert three_actions.q_values_shape == (8, 3)
