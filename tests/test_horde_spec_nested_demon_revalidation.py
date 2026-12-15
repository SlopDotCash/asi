"""HordeSpec must revalidate nested GVFSpec values, not only their type."""

from __future__ import annotations

import pytest

from alberta_framework.core.types import DemonType, GVFSpec, create_horde_spec


def _demon() -> GVFSpec:
    return GVFSpec(
        name="d0",
        demon_type=DemonType.PREDICTION,
        gamma=0.9,
        lamda=0.0,
        cumulant_index=0,
    )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("gamma", 2.0, "gamma"),
        ("lamda", -0.5, "lamda"),
        ("cumulant_index", -2, "cumulant_index"),
        ("terminal_reward", float("inf"), "terminal_reward"),
        ("name", "", "name"),
    ],
)
def test_horde_spec_revalidates_nested_demons(
    field: str, value: object, match: str
) -> None:
    demon = _demon()
    object.__setattr__(demon, field, value)
    with pytest.raises(ValueError, match=match):
        create_horde_spec([demon])


def test_horde_spec_accepts_valid_nested_demon() -> None:
    spec = create_horde_spec([_demon()])
    assert spec.demons[0].gamma == 0.9
