"""Regression: a security rollout must be one continuous trajectory."""

import pytest

from alberta_framework.security import (
    SecurityAction,
    SecurityFeatureSchema,
    SecurityRolloutStep,
    validate_security_rollout,
)

SCHEMA = SecurityFeatureSchema(names=("risk", "load"))


def _step(
    state: tuple[float, float],
    next_state: tuple[float, float],
    *,
    terminated: bool = False,
    truncated: bool = False,
) -> SecurityRolloutStep:
    return SecurityRolloutStep(
        state=state,
        action=SecurityAction.PASS,
        reward=0.0,
        next_state=next_state,
        terminated=terminated,
        truncated=truncated,
    )


def test_disconnected_rollout_steps_are_refused() -> None:
    steps = [
        _step((0.0, 0.0), (1.0, 0.5)),
        # Starts somewhere the previous transition never landed.
        _step((9.0, 9.0), (9.5, 9.0)),
    ]
    with pytest.raises(ValueError, match="does not continue"):
        validate_security_rollout(steps, SCHEMA)


def test_continuous_rollout_is_accepted() -> None:
    steps = [
        _step((0.0, 0.0), (1.0, 0.5)),
        _step((1.0, 0.5), (2.0, 0.5), terminated=True),
    ]
    validate_security_rollout(steps, SCHEMA)


def test_new_episode_after_termination_may_restart() -> None:
    steps = [
        _step((0.0, 0.0), (1.0, 0.5), terminated=True),
        _step((0.0, 0.0), (0.5, 0.0)),
    ]
    validate_security_rollout(steps, SCHEMA)


def test_new_episode_after_truncation_may_restart() -> None:
    steps = [
        _step((0.0, 0.0), (1.0, 0.5), truncated=True),
        _step((0.0, 0.0), (0.5, 0.0)),
    ]
    validate_security_rollout(steps, SCHEMA)
