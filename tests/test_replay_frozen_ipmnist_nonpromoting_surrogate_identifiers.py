"""replay_frozen_ipmnist_nonpromoting surrogate strings fail closed."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.replay_frozen_ipmnist_nonpromoting import (
    COMPARISON_ID,
    RESULT_SCHEMA,
    validate_replay_frozen_result,
)

pytestmark = pytest.mark.unit

_KEYS = (
    "schema", "comparison_id", "paper_revisions", "official_commits",
    "protocol_gaps", "arm", "family", "seed", "n_tasks", "task_length",
    "input_dim", "hidden1", "hidden2", "n_classes", "observations",
    "allowed_boundary_information", "allowed_task_information",
    "hyperparameters", "metrics", "resources", "outcome",
    "negative_outcome_retained", "development_only",
    "scientific_promotion_allowed",
)


def _payload(revisions: object) -> dict[str, object]:
    payload: dict[str, object] = dict.fromkeys(_KEYS)
    payload.update(
        schema=RESULT_SCHEMA,
        comparison_id=COMPARISON_ID,
        paper_revisions=revisions,
    )
    return payload


def test_rejects_surrogate_revision() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        validate_replay_frozen_result(_payload(["bad\ud800"]))


def test_rejects_surrogate_revision_low() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        validate_replay_frozen_result(_payload(["ok", "bad\udfff"]))


def test_ordinary_revisions_pass_string_gate() -> None:
    # Ordinary strings clear _strings; validation then refuses drift.
    with pytest.raises(ValueError, match="paper revisions drift"):
        validate_replay_frozen_result(_payload(["ordinary"]))
