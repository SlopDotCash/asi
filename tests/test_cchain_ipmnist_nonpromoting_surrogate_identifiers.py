"""cchain_ipmnist_nonpromoting surrogate strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.cchain_ipmnist_nonpromoting import (
    ADAPTATION_ID,
    COMPARABILITY_GAPS,
    COMPARISON_ID,
    OFFICIAL_COMMIT,
    PAPER_REVISION,
    RESULT_SCHEMA,
    validate_cchain_development_result,
)

pytestmark = pytest.mark.unit

_KEYS = (
    "schema", "comparison_id", "paper_revision", "official_commit",
    "adaptation_id", "comparability_gaps", "arm", "seed",
    "development_seed_protocol", "n_tasks", "task_length", "input_dim",
    "hidden1", "hidden2", "n_classes", "observations", "updates",
    "allowed_boundary_information", "allowed_task_information",
    "hyperparameters", "metrics", "resources", "outcome",
    "outcome_retained", "development_only", "scientific_promotion_allowed",
)


def _payload(gaps: object) -> dict[str, object]:
    payload: dict[str, object] = dict.fromkeys(_KEYS)
    payload.update(
        schema=RESULT_SCHEMA,
        comparison_id=COMPARISON_ID,
        paper_revision=PAPER_REVISION,
        official_commit=OFFICIAL_COMMIT,
        adaptation_id=ADAPTATION_ID,
        comparability_gaps=gaps,
    )
    return payload


def test_rejects_surrogate_gap() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        validate_cchain_development_result(_payload(["bad\ud800"]))


def test_rejects_surrogate_gap_low() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        validate_cchain_development_result(_payload(["ok", "bad\udfff"]))


def test_ordinary_gaps_pass_string_gate() -> None:
    # Ordinary gaps clear _strings; validation then refuses the dummy arm.
    with pytest.raises(ValueError, match="arm must be one of"):
        validate_cchain_development_result(_payload(list(COMPARABILITY_GAPS)))
