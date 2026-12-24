"""world_model_qualification surrogate strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.world_model_qualification import WorldModelSmokeArm

pytestmark = pytest.mark.unit


def _arm(**overrides: object) -> WorldModelSmokeArm:
    values: dict[str, object] = {
        "arm_id": "observation_space",
        "metric_space": "observation_mse",
        "prequential_losses": (0.0,),
        "persistent_bytes": 1,
        "environment_steps": 1,
        "model_updates": 1,
        "model_queries": 1,
    }
    values.update(overrides)
    return WorldModelSmokeArm(**values)  # type: ignore[arg-type]


def test_rejects_surrogate_arm_id() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _arm(arm_id="bad\ud800")


def test_rejects_surrogate_metric_space_low() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _arm(metric_space="bad\udfff")


def test_ordinary_arm_accepted() -> None:
    assert _arm().arm_id == "observation_space"
