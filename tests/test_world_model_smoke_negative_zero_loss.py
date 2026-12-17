"""Canonical zero spelling in world-model smoke arm losses."""

from __future__ import annotations

import math

import pytest

from alberta_framework.benchmarks.world_model_qualification import WorldModelSmokeArm

pytestmark = pytest.mark.unit


def _arm(losses: tuple[float, ...]) -> WorldModelSmokeArm:
    return WorldModelSmokeArm(
        arm_id="observation_space",
        metric_space="observation_mse",
        prequential_losses=losses,
        persistent_bytes=16,
        environment_steps=len(losses),
        model_updates=len(losses),
        model_queries=len(losses),
    )


def test_negative_zero_loss_is_stored_as_positive_zero() -> None:
    arm = _arm((-0.0, 0.25))

    assert arm.prequential_losses[0] == 0.0
    assert math.copysign(1.0, arm.prequential_losses[0]) == 1.0
    assert arm.prequential_losses[1] == 0.25


def test_positive_zero_and_nonzero_losses_are_unchanged() -> None:
    arm = _arm((0.0, 1.5))

    assert arm.prequential_losses == (0.0, 1.5)
    assert math.copysign(1.0, arm.prequential_losses[0]) == 1.0
