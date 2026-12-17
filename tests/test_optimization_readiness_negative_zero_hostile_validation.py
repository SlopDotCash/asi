"""Negative-zero spellings of non-negative receipt quantities are refused.

Every non-negative float in a development-result receipt is a quantity whose
genuine zero is ``+0.0``: ``gradient_norm`` and ``parameter_norm`` are square
roots, ``optimization_readiness`` is a quotient/product of non-negative
terms (see ``estimate_optimization_readiness``), and ``timing_seconds`` is an
elapsed clock difference.  ``-0.0 < 0.0`` is False, so a bare range check
accepts the negative-zero spelling, and the respelled receipt serializes to
different JSON bytes (``-0.0`` versus ``0.0``) for identical evidence.  The
signed ``future_relative_loss_reduction`` field is deliberately untouched.
"""

from __future__ import annotations

import copy
import math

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


_NONNEGATIVE_FIELDS = (
    ("resources", "timing_seconds"),
    ("metrics", "optimization_readiness"),
    ("metrics", "gradient_norm"),
    ("metrics", "parameter_norm"),
)


@pytest.mark.parametrize(("section", "field"), _NONNEGATIVE_FIELDS)
def test_negative_zero_nonnegative_receipt_float_is_refused(
    section: str, field: str
) -> None:
    payload = _result_payload()
    target = payload[section]
    assert isinstance(target, dict)
    target[field] = -0.0
    if field == "gradient_norm":
        metrics = payload["metrics"]
        assert isinstance(metrics, dict)
        metrics["optimization_readiness"] = 0.0
    with pytest.raises(ValueError, match=field):
        validate_development_result(payload)


@pytest.mark.parametrize(("section", "field"), _NONNEGATIVE_FIELDS)
def test_positive_zero_nonnegative_receipt_float_stays_valid(
    section: str, field: str
) -> None:
    payload = _result_payload()
    target = payload[section]
    assert isinstance(target, dict)
    target[field] = 0.0
    if field == "gradient_norm":
        metrics = payload["metrics"]
        assert isinstance(metrics, dict)
        metrics["optimization_readiness"] = 0.0
    receipt = validate_development_result(payload)
    value = (
        receipt.resources.timing_seconds
        if field == "timing_seconds"
        else getattr(receipt, field)
    )
    assert value == 0.0
    assert math.copysign(1.0, value) > 0.0


def test_signed_future_gain_negative_zero_stays_valid() -> None:
    payload = _result_payload()
    metrics = payload["metrics"]
    assert isinstance(metrics, dict)
    metrics["future_relative_loss_reduction"] = -0.0
    receipt = validate_development_result(copy.deepcopy(payload))
    assert receipt.future_relative_loss_reduction == 0.0
