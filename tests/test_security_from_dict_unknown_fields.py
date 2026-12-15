"""Unknown fields in security records must not be silently dropped.

A typo'd key (``versoin``, ``truncatd``) previously fell back to the
default for the intended field, so the reconstructed record silently
differed from the serialized one.
"""

from __future__ import annotations

import pytest

from alberta_framework.security import (
    SecurityAction,
    SecurityFeatureSchema,
    SecurityRolloutStep,
)

pytestmark = pytest.mark.unit


def test_schema_from_dict_rejects_unknown_field() -> None:
    payload = SecurityFeatureSchema(names=("a",)).to_dict()
    payload["versoin"] = "security-gym-v2"
    with pytest.raises(ValueError, match="unknown fields"):
        SecurityFeatureSchema.from_dict(payload)


def test_schema_from_dict_round_trips_known_fields() -> None:
    schema = SecurityFeatureSchema(names=("a", "b"))
    assert SecurityFeatureSchema.from_dict(schema.to_dict()) == schema


def test_rollout_from_dict_rejects_unknown_field() -> None:
    step = SecurityRolloutStep(
        state=(0.0,),
        action=SecurityAction.PASS,
        reward=0.0,
        next_state=(0.0,),
        terminated=False,
    )
    payload = step.to_dict()
    payload["truncatd"] = True
    with pytest.raises(ValueError, match="unknown fields"):
        SecurityRolloutStep.from_dict(payload)


def test_rollout_from_dict_round_trips_known_fields() -> None:
    step = SecurityRolloutStep(
        state=(0.0,),
        action=SecurityAction.PASS,
        reward=0.0,
        next_state=(0.0,),
        terminated=False,
        truncated=True,
    )
    assert SecurityRolloutStep.from_dict(step.to_dict()) == step
