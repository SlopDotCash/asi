"""World-model smoke arm blank identities."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.world_model_qualification import WorldModelSmokeArm


def test_a_blank_arm_id_is_refused() -> None:
    for arm_id in ("", " ", "\t"):
        with pytest.raises(ValueError, match="arm_id"):
            WorldModelSmokeArm(arm_id, "pixels", (0.0,), 1, 1, 1, 1)
    arm = WorldModelSmokeArm("ftl", "pixels", (0.0,), 1, 1, 1, 1)
    assert arm.arm_id == "ftl"
