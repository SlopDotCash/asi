"""Hostile negative-zero gate for recurring-feature seed NMSE evidence.

Producer NMSE is a ratio of squared-error means (``_nmse`` in
``recurring_feature_gate``), so genuine zero NMSE is always ``+0.0`` and
is emitted through ``_finite_float``.  A JSON ``-0.0`` in digest-covered
seed evidence compares equal to ``0.0``, passes every non-negativity
check, and recomputes the same canonical aggregate (NumPy medians
normalize ``-0.0`` to ``+0.0``), yet canonical JSON keeps the spellings
distinct -- so a rehashed ``-0.0`` validates under a second digest for
identical evidence.  These tests pin the producer spelling: rehashed
negative-zero seed NMSE must be refused with the existing documented
errors, while genuine ``+0.0`` stays valid.
"""

from __future__ import annotations

import copy
import math
from datetime import UTC, datetime
from typing import Any

import pytest

from alberta_framework.evaluation.recurring_feature_artifact import (
    _is_negative_zero,
    build_recurring_feature_artifact,
    scientific_payload_sha256,
    validate_recurring_feature_artifact,
)
from alberta_framework.recurring_feature_gate import (
    EVIDENCE_SEEDS,
    PHASE_TASKS,
    TASK_NAMES,
    TASK_PAIRS,
    FeatureMemoryBudget,
    PhaseEvidence,
    RecurringFeatureGateResult,
    RecurringFeatureProtocol,
    RecurringFeatureSeedEvidence,
    RecurringFeatureVariantEvidence,
    TaskRecoveryEvidence,
)

pytestmark = pytest.mark.scientific

_ALL_PAIRS = tuple(
    (left, right) for left in range(6) for right in range(left + 1, 6)
)


def _seed(
    seed: int,
    *,
    nmse: tuple[float, float, float, float],
    active_pairs: tuple[tuple[int, int], ...],
) -> RecurringFeatureSeedEvidence:
    occurrences: dict[str, int] = {task: 0 for task in TASK_NAMES}
    phases: list[PhaseEvidence] = []
    for index, task in enumerate(PHASE_TASKS):
        occurrences[task] += 1
        recovery_steps = 30 if occurrences[task] == 1 else 10
        phases.append(PhaseEvidence(index, task, occurrences[task], 1.0, recovery_steps))
    recoveries = tuple(
        TaskRecoveryEvidence(task, 30, (10,) * (occurrences[task] - 1))
        for task in TASK_NAMES
    )
    return RecurringFeatureSeedEvidence(
        seed=seed,
        final_heldout_nmse=nmse,
        active_pairs=active_pairs,
        candidate_pairs=_ALL_PAIRS,
        phase_evidence=tuple(phases),
        task_recovery=recoveries,
        steps_seen=RecurringFeatureProtocol().total_steps,
    )


def _accepted_result() -> RecurringFeatureGateResult:
    retained = tuple(
        _seed(seed, nmse=(0.0, 0.0, 0.0, 1.0), active_pairs=TASK_PAIRS[:3])
        for seed in EVIDENCE_SEEDS
    )
    baseline = tuple(
        _seed(seed, nmse=(1.0, 1.0, 1.0, 1.0), active_pairs=((0, 1), (2, 3), (0, 5)))
        for seed in EVIDENCE_SEEDS
    )
    return RecurringFeatureGateResult(
        protocol=RecurringFeatureProtocol(),
        memory_budget=FeatureMemoryBudget(3, 15, 4),
        retained=RecurringFeatureVariantEvidence("retained", 0.999, retained),
        no_retention=RecurringFeatureVariantEvidence("no_retention", None, baseline),
    )


@pytest.fixture(scope="module")
def accepted_artifact() -> dict[str, Any]:
    return build_recurring_feature_artifact(
        _accepted_result(),
        gate_wall_seconds=0.0,
        generated_at=datetime(2026, 7, 30, tzinfo=UTC),
    )


def _scientific(artifact: dict[str, Any]) -> dict[str, Any]:
    scientific = artifact["scientific_payload"]
    assert isinstance(scientific, dict)
    return scientific


def _rehash(artifact: dict[str, Any]) -> None:
    digest = artifact["scientific_digest"]
    assert isinstance(digest, dict)
    digest["sha256"] = scientific_payload_sha256(_scientific(artifact))


def test_synthetic_artifact_with_canonical_zero_nmse_is_valid_and_accepted(
    accepted_artifact: dict[str, Any],
) -> None:
    validation = validate_recurring_feature_artifact(accepted_artifact)
    assert validation.valid, validation.errors
    assert validation.accepted
    assert validation.errors == ()


def test_rehashed_negative_zero_final_heldout_nmse_is_refused(
    accepted_artifact: dict[str, Any],
) -> None:
    artifact = copy.deepcopy(accepted_artifact)
    summaries = _scientific(artifact)["seed_summaries"]
    summaries[0]["retained"]["final_heldout_nmse"]["A"] = -0.0
    _rehash(artifact)

    validation = validate_recurring_feature_artifact(artifact)

    assert not validation.valid
    assert not validation.accepted
    assert any("has invalid A NMSE" in error for error in validation.errors)


def test_rehashed_negative_zero_prequential_nmse_is_refused(
    accepted_artifact: dict[str, Any],
) -> None:
    artifact = copy.deepcopy(accepted_artifact)
    summaries = _scientific(artifact)["seed_summaries"]
    summaries[0]["retained"]["phase_evidence"][0]["prequential_nmse"] = -0.0
    _rehash(artifact)

    validation = validate_recurring_feature_artifact(artifact)

    assert not validation.valid
    assert not validation.accepted
    assert any("prequential_nmse is invalid" in error for error in validation.errors)


def test_rehashed_positive_zero_prequential_nmse_stays_valid(
    accepted_artifact: dict[str, Any],
) -> None:
    artifact = copy.deepcopy(accepted_artifact)
    summaries = _scientific(artifact)["seed_summaries"]
    summaries[0]["retained"]["phase_evidence"][0]["prequential_nmse"] = 0.0
    _rehash(artifact)

    validation = validate_recurring_feature_artifact(artifact)

    assert validation.valid, validation.errors
    assert validation.accepted


def test_negative_zero_mints_a_second_digest_for_identical_evidence(
    accepted_artifact: dict[str, Any],
) -> None:
    artifact = copy.deepcopy(accepted_artifact)
    summaries = _scientific(artifact)["seed_summaries"]
    summaries[0]["retained"]["final_heldout_nmse"]["A"] = -0.0

    assert scientific_payload_sha256(_scientific(artifact)) != (
        scientific_payload_sha256(_scientific(accepted_artifact))
    )


def test_is_negative_zero_helper() -> None:
    assert _is_negative_zero(-0.0)
    assert not _is_negative_zero(0.0)
    assert not _is_negative_zero(0.25)
    assert not _is_negative_zero(-0.25)
    assert math.copysign(1.0, -0.0) < 0.0
