"""Optimization-readiness receipt identity strings must be canonical."""

from __future__ import annotations

from copy import deepcopy

import pytest

from alberta_framework.evaluation.optimization_readiness import (
    validate_development_result,
)


def _payload() -> dict[str, object]:
    return {
        "schema": "asi.optimization-readiness.development-result.v1",
        "comparison_id": "or-dev-001",
        "arm_id": "candidate",
        "protocol": {
            "schema": "asi.optimization-readiness.protocol.v1",
            "seed": 7,
            "checkpoint": "checkpoint-0042",
            "task": "ipmnist-permutation-3",
            "updates": 128,
            "observations": 1_291_024,
            "full_validation_observations": 10_000,
            "mini_batch_size": 4,
            "diagnostic_batch_count": 128,
            "future_gain_steps": 1,
            "future_gain_rollout_count": 128,
            "future_gain_batch_size": 4,
            "future_gain_step_size": 1e-3,
            "parameter_count": 16,
            "sampling_provenance": (
                "caller_reported_independent_with_replacement_not_verified_from_gradients"
            ),
            "allowed_boundary_information": ["task_start"],
            "allowed_task_information": [
                "current_validation_inputs",
                "current_validation_labels",
            ],
        },
        "resources": {
            "schema": "asi.optimization-readiness.resources.v1",
            "persistent_bytes": 4096,
            "peak_working_set_bytes": 129 * 16 * 8,
            "environment_steps": 0,
            "data_steps": 1_291_024,
            "model_queries": 1_291_024,
            "parameter_updates": 128,
            "timing_seconds": 1.25,
            "timing_is_telemetry_only": True,
        },
        "metrics": {
            "optimization_readiness": 0.25,
            "gradient_norm": 0.5,
            "representation_energy_rank_0_99": 8,
            "curvature_energy_rank_0_99": 5,
            "parameter_norm": 12.0,
            "future_relative_loss_reduction": -0.1,
        },
        "reported_outcome": "rejected",
        "reported_outcome_retained": True,
        "development_only": True,
        "scientific_promotion_allowed": False,
    }


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        (None, "comparison_id", "   "),
        (None, "arm_id", " candidate "),
        ("protocol", "checkpoint", "checkpoint-0042\n"),
        ("protocol", "task", "\tipmnist-permutation-3"),
        (None, "comparison_id", "or\u0085dev-001"),
        (None, "arm_id", "candidate\u009fv2"),
        ("protocol", "checkpoint", "checkpoint\x7f0042"),
    ],
)
def test_blank_padded_or_control_identity_is_refused(
    section: str | None, field: str, value: str
) -> None:
    payload = deepcopy(_payload())
    target = payload if section is None else payload[section]
    assert isinstance(target, dict)
    target[field] = value
    with pytest.raises(ValueError, match=field):
        validate_development_result(payload)


def test_canonical_identity_still_validates() -> None:
    assert validate_development_result(_payload()).arm_id == "candidate"
