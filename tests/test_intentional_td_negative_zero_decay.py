"""Regression: a negative-zero decay is stored as canonical +0.0."""

import math

import pytest

from alberta_framework.core.intentional_td import IntentionalTDConfig


@pytest.mark.parametrize("field", ["gamma", "lamda", "beta2", "beta_clip"])
def test_negative_zero_decay_is_canonicalized(field: str) -> None:
    config = IntentionalTDConfig(**{field: -0.0})  # type: ignore[arg-type]
    value = getattr(config, field)
    assert value == 0.0
    assert math.copysign(1.0, value) > 0.0


def test_positive_zero_and_ordinary_decays_are_unchanged() -> None:
    config = IntentionalTDConfig(gamma=0.0, lamda=0.5, beta2=0.999, beta_clip=0.0)
    assert math.copysign(1.0, config.gamma) > 0.0
    assert config.lamda == 0.5
    assert config.beta2 == 0.999
    assert math.copysign(1.0, config.beta_clip) > 0.0
