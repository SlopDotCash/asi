"""l2er_ipmnist_nonpromoting surrogate strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.l2er_ipmnist_nonpromoting import (
    COMPARISON_ID,
    OFFICIAL_COMMIT,
    PAPER_REVISION,
    RESULT_SCHEMA,
    validate_l2er_development_result,
)

pytestmark = pytest.mark.unit

_KEYS = (
    "schema", "comparison_id", "paper_revision", "official_commit", "arm",
    "seed", "n_tasks", "task_length", "input_dim", "hidden1", "hidden2",
    "n_classes", "observations", "supervised_updates",
    "effective_rank_updates", "total_optimizer_updates",
    "allowed_boundary_information", "allowed_task_information",
    "hyperparameters", "metrics", "resources", "outcome",
    "outcome_retained", "development_only", "scientific_promotion_allowed",
)


def _payload(boundary: object, task_info: object) -> dict[str, object]:
    payload: dict[str, object] = dict.fromkeys(_KEYS)
    payload.update(
        schema=RESULT_SCHEMA,
        comparison_id=COMPARISON_ID,
        paper_revision=PAPER_REVISION,
        official_commit=OFFICIAL_COMMIT,
        arm="l2er_mechanism_off",
        seed=0, n_tasks=1, task_length=1, input_dim=1, hidden1=1, hidden2=1,
        n_classes=2, observations=1, supervised_updates=1,
        effective_rank_updates=0, total_optimizer_updates=1,
        allowed_boundary_information=boundary,
        allowed_task_information=task_info,
    )
    return payload


def test_rejects_surrogate_boundary() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        validate_l2er_development_result(_payload(["bad\ud800"], ["current_example_label"]))


def test_rejects_surrogate_task_info_low() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        validate_l2er_development_result(_payload([], ["bad\udfff"]))


def test_ordinary_strings_pass_string_gate() -> None:
    # Ordinary strings clear _strings; validation then refuses dummy hp.
    with pytest.raises(ValueError, match="hyperparameters must be an exact object"):
        validate_l2er_development_result(_payload([], ["current_example_label"]))
