"""Surrogate identity strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.core.types import DemonType, GVFSpec

pytestmark = pytest.mark.unit


def test_rejects_surrogate_demon_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        GVFSpec(name="d\ud800", demon_type=DemonType.PREDICTION, gamma=0.9, lamda=0.5, cumulant_index=0)


def test_ordinary_still_accepted() -> None:
    spec = GVFSpec(name="demon-a", demon_type=DemonType.PREDICTION, gamma=0.9, lamda=0.5, cumulant_index=0)
    assert spec.name == "demon-a"
