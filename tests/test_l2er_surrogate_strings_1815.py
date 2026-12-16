"""Surrogate strings in L2-ER receipts must fail as ValueError, not encode errors."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.l2er_ipmnist_nonpromoting import (
    COMPARISON_ID,
    OFFICIAL_COMMIT,
    PAPER_REVISION,
    RESULT_SCHEMA,
    validate_l2er_development_result,
)


def _payload() -> dict[str, object]:
    return {
        "schema": RESULT_SCHEMA,
        "comparison_id": COMPARISON_ID,
        "paper_revision": PAPER_REVISION,
        "official_commit": OFFICIAL_COMMIT,
        "arm": "l2er_mechanism_off",
        "seed": 0,
        "n_tasks": 1,
        "task_length": 100,
        "input_dim": 2,
        "hidden1": 2,
        "hidden2": 2,
        "n_classes": 2,
        "observations": 100,
        "supervised_updates": 100,
        "effective_rank_updates": 0,
        "total_optimizer_updates": 100,
        "allowed_boundary_information": [],
        "allowed_task_information": ["current_example_label"],
        "hyperparameters": {
            "step_size": 1e-3,
            "weight_decay": 0.0,
            "er_step_size": 0.0,
            "er_batch_size": 100.0,
            "er_steps_per_batch": 1.0,
            "er_epsilon": 1e-8,
            "er_enabled": 0.0,
        },
        "metrics": {
            "mean_online_accuracy": 0.5,
            "mean_loss": 0.0,
            "mean_plasticity": 0.0,
        },
        "resources": {
            "persistent_bytes": 877,
            "environment_steps": 0,
            "data_steps": 100,
            "model_queries": 200,
            "timing_seconds": 0.0,
            "timing_is_telemetry_only": True,
        },
        "outcome": "inconclusive",
        "outcome_retained": True,
        "development_only": True,
        "scientific_promotion_allowed": False,
    }


def test_valid_payload_still_validates() -> None:
    assert validate_l2er_development_result(_payload())["arm"] == "l2er_mechanism_off"


@pytest.mark.parametrize(
    "field",
    ["allowed_boundary_information", "allowed_task_information"],
)
def test_surrogate_string_is_a_value_error_not_an_encode_error(field: str) -> None:
    payload = _payload()
    payload[field] = ["\ud800"]
    with pytest.raises(ValueError) as excinfo:
        validate_l2er_development_result(payload)
    assert type(excinfo.value) is ValueError
    assert "list of non-empty strings" in str(excinfo.value)
