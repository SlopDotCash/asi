"""Surrogate strings in C-CHAIN receipts must fail as ValueError, not encode errors."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.cchain_ipmnist_nonpromoting import (
    ADAPTATION_ID,
    COMPARABILITY_GAPS,
    COMPARISON_ID,
    DEVELOPMENT_SEEDS,
    OFFICIAL_COMMIT,
    PAPER_REVISION,
    RESULT_SCHEMA,
    validate_cchain_development_result,
)


def _payload() -> dict[str, object]:
    return {
        "schema": RESULT_SCHEMA,
        "comparison_id": COMPARISON_ID,
        "paper_revision": PAPER_REVISION,
        "official_commit": OFFICIAL_COMMIT,
        "adaptation_id": ADAPTATION_ID,
        "comparability_gaps": list(COMPARABILITY_GAPS),
        "arm": "cchain_mechanism_off",
        "seed": 0,
        "development_seed_protocol": list(DEVELOPMENT_SEEDS),
        "n_tasks": 1,
        "task_length": 1,
        "input_dim": 1,
        "hidden1": 1,
        "hidden2": 1,
        "n_classes": 2,
        "observations": 1,
        "updates": 1,
        "allowed_boundary_information": [],
        "allowed_task_information": ["current_example_label"],
        "hyperparameters": {},
        "metrics": {},
        "resources": {},
        "outcome": "inconclusive",
        "outcome_retained": True,
        "development_only": True,
        "scientific_promotion_allowed": False,
    }


@pytest.mark.parametrize(
    "field",
    [
        "comparability_gaps",
        "allowed_boundary_information",
        "allowed_task_information",
    ],
)
def test_surrogate_string_is_a_value_error_not_an_encode_error(field: str) -> None:
    payload = _payload()
    payload[field] = ["\ud800"]
    with pytest.raises(ValueError) as excinfo:
        validate_cchain_development_result(payload)
    assert type(excinfo.value) is ValueError
    assert "bounded list of non-empty UTF-8 strings" in str(excinfo.value)
