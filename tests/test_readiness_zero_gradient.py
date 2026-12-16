"""A zero gradient norm cannot carry a positive optimization readiness."""

from __future__ import annotations

import copy

import pytest

from alberta_framework.evaluation.optimization_readiness import (
    validate_development_result,
)


def _result_payload() -> dict[str, object]:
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


def test_positive_readiness_with_zero_gradient_norm_is_refused() -> None:
    payload = copy.deepcopy(_result_payload())
    metrics = payload["metrics"]
    assert isinstance(metrics, dict)
    metrics["gradient_norm"] = 0.0
    # The payload reports optimization_readiness 0.25, which the OR
    # equations cannot produce from a zero gradient.
    with pytest.raises(ValueError, match="gradient_norm is zero"):
        validate_development_result(payload)


def test_zero_readiness_with_zero_gradient_norm_is_accepted() -> None:
    payload = copy.deepcopy(_result_payload())
    metrics = payload["metrics"]
    assert isinstance(metrics, dict)
    metrics["gradient_norm"] = 0.0
    metrics["optimization_readiness"] = 0.0
    receipt = validate_development_result(payload)
    assert receipt.gradient_norm == 0.0
    assert receipt.optimization_readiness == 0.0


def test_positive_readiness_with_nonzero_gradient_norm_is_accepted() -> None:
    receipt = validate_development_result(_result_payload())
    assert receipt.gradient_norm == 0.5
    assert receipt.optimization_readiness == 0.25
