"""ControllerBudget byte accounting must cover its counted scalars."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.continual_ia import ControllerBudget

pytestmark = pytest.mark.unit


def _budget(**overrides: object) -> ControllerBudget:
    fields: dict[str, object] = {
        "state_scalars": 4,
        "state_bytes": 16,
        "observation_scalars": 2,
        "action_scalars_per_step": 1,
        "interaction_steps": 10,
        "ia_attached": True,
    }
    fields.update(overrides)
    return ControllerBudget(**fields)  # type: ignore[arg-type]


def test_state_bytes_below_scalar_count_is_refused() -> None:
    with pytest.raises(ValueError, match="state_bytes"):
        _budget(state_bytes=3)


def test_zero_scalars_with_positive_bytes_is_refused() -> None:
    with pytest.raises(ValueError, match="state_bytes"):
        _budget(state_scalars=0, state_bytes=8)


def test_zero_state_and_one_byte_per_scalar_are_legal() -> None:
    assert _budget(state_scalars=0, state_bytes=0).state_bytes == 0
    assert _budget(state_bytes=4).state_bytes == 4
