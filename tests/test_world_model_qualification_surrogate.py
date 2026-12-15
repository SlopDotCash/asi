"""World-model smoke arm identifiers must be valid UTF-8, not surrogates."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.world_model_qualification import WorldModelSmokeArm

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("arm_id", "metric_space"),
    [("arm\ud800", "observation_mse"), ("sparse_ftl", "mse\udfff")],
)
def test_surrogate_arm_identity_is_refused_as_value_error(
    arm_id: str, metric_space: str
) -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        WorldModelSmokeArm(arm_id, metric_space, (0.0,), 1, 1, 1, 1)


def test_ordinary_arm_identity_is_accepted() -> None:
    arm = WorldModelSmokeArm("sparse_ftl", "observation_delta_mse", (0.0,), 1, 1, 1, 1)
    assert arm.arm_id == "sparse_ftl"
