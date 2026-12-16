"""Negative-zero associative-memory config rates are not a second zero."""

from __future__ import annotations

import math

import numpy as np
import pytest

from alberta_framework.core.associative_memory import AssociativeMemoryConfig


def _config(**overrides: object) -> AssociativeMemoryConfig:
    values: dict[str, object] = {
        "vocab_size": 4,
        "block_size": 8,
        "suffix_length": 2,
        "max_features": 4,
    }
    values.update(overrides)
    return AssociativeMemoryConfig(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field",
    ["retention", "utility_decay", "utility_lr", "scope_lr", "budget_lr"],
)
@pytest.mark.parametrize("value", [-0.0, np.float32(-0.0)])
def test_negative_zero_config_rate_is_refused(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        _config(**{field: value})


def test_negative_zero_rate_is_refused_from_serialized_config() -> None:
    payload = _config().to_config()
    payload["retention"] = -0.0
    with pytest.raises(ValueError, match="retention"):
        AssociativeMemoryConfig.from_config(payload)


def test_canonical_zero_config_rates_stay_legal() -> None:
    config = _config(retention=0.0, utility_lr=0.0, scope_lr=0, budget_lr=0.0)
    for value in (config.retention, config.utility_lr, config.scope_lr, config.budget_lr):
        assert value == 0.0
        assert math.copysign(1.0, value) > 0.0
