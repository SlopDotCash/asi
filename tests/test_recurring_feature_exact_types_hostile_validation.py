"""Hostile exact-type bindings for recurring-feature reconstructed evidence.

The validator binds digest-covered claims to reconstructed producer
evidence.  Producer floats are exact floats (``_finite_float``,
``float(...)``, criteria constants), so a rehashed type-only alias -- JSON
``1`` for ``1.0``, ``-0.0`` for ``0.0``, ``True`` for ``1``, ``6.0`` for
``6`` -- is a second digest for identical evidence and must be refused
with the existing documented errors.  On main, bare dict ``!=`` compares
and ``_finite_number`` parsing credit every alias below.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from alberta_framework.evaluation.recurring_feature_artifact import (
    _canonical_payloads_match,
    _exact_finite_float,
    _exact_floats_match,
    _finite_number,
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


def _check(artifact: dict[str, Any], name: str) -> dict[str, Any]:
    checks = _scientific(artifact)["acceptance"]["checks"]
    for check in checks:
        if check["name"] == name:
            return check
    raise AssertionError(name)


def test_synthetic_exact_artifact_is_valid_and_accepted(
    accepted_artifact: dict[str, Any],
) -> None:
    validation = validate_recurring_feature_artifact(accepted_artifact)
    assert validation.valid, validation.errors
    assert validation.accepted
    assert validation.errors == ()


def _set_config_target_amplitude_int(artifact: dict[str, Any]) -> None:
    _scientific(artifact)["configuration"]["target_amplitude"] = 1


def _set_config_feature_dim_float(artifact: dict[str, Any]) -> None:
    _scientific(artifact)["configuration"]["feature_dim"] = 6.0


def _set_config_refresh_int(artifact: dict[str, Any]) -> None:
    _scientific(artifact)["configuration"]["refresh_candidates"] = 0


def _set_criteria_rate_int(artifact: dict[str, Any]) -> None:
    _scientific(artifact)["criteria"]["minimum_retained_all_critical_rate"] = 1


def _set_bootstrap_resamples_float(artifact: dict[str, Any]) -> None:
    _scientific(artifact)["bootstrap"]["resamples"] = 10000.0


def _set_memory_output_heads_float(artifact: dict[str, Any]) -> None:
    _scientific(artifact)["memory_budget"]["output_heads"] = 4.0


def _set_memory_counted_int(artifact: dict[str, Any]) -> None:
    _scientific(artifact)["memory_budget"]["candidate_archive_is_counted_memory"] = 1


def _set_protocol_seed_bool(artifact: dict[str, Any]) -> None:
    seed_roles = _scientific(artifact)["protocol"]["seed_roles"]
    seed_roles["development_and_threshold_calibration"][1] = True


def _set_aggregate_rate_int(artifact: dict[str, Any]) -> None:
    _scientific(artifact)["aggregate"]["retained"]["all_critical_retention_rate"] = 1


def _set_aggregate_rate_negative_zero(artifact: dict[str, Any]) -> None:
    _scientific(artifact)["aggregate"]["no_retention"]["all_critical_retention_rate"] = -0.0


def _set_aggregate_seed_count_float(artifact: dict[str, Any]) -> None:
    _scientific(artifact)["aggregate"]["seed_count"] = 30.0


def _set_aggregate_median_steps_int(artifact: dict[str, Any]) -> None:
    _scientific(artifact)["aggregate"]["retained"]["median_recurrence_recovery_steps"] = 10


def _set_seed_nmse_int(artifact: dict[str, Any]) -> None:
    summary = _scientific(artifact)["seed_summaries"][0]
    summary["retained"]["final_heldout_nmse"]["A"] = 0


def _set_phase_nmse_int(artifact: dict[str, Any]) -> None:
    summary = _scientific(artifact)["seed_summaries"][0]
    summary["retained"]["phase_evidence"][0]["prequential_nmse"] = 1


def _set_check_actual_int(artifact: dict[str, Any]) -> None:
    _check(artifact, "canonical_protocol")["actual"] = 1


def _set_check_seed_count_actual_int(artifact: dict[str, Any]) -> None:
    _check(artifact, "minimum_seed_count")["actual"] = 30


def _set_check_threshold_negative_zero(artifact: dict[str, Any]) -> None:
    _check(artifact, "recurrence_faster_than_acquisition")["threshold"] = -0.0


def _set_check_threshold_int(artifact: dict[str, Any]) -> None:
    _check(artifact, "canonical_protocol")["threshold"] = 1


@pytest.mark.parametrize(
    ("mutate", "error_fragment"),
    (
        (_set_config_target_amplitude_int, "configuration is not canonical v1"),
        (_set_config_feature_dim_float, "configuration is not canonical v1"),
        (_set_config_refresh_int, "configuration is not canonical v1"),
        (_set_criteria_rate_int, "criteria are not canonical v1"),
        (_set_bootstrap_resamples_float, "bootstrap policy is not canonical v1"),
        (_set_memory_output_heads_float, "memory budget is not canonical v1"),
        (_set_memory_counted_int, "memory budget is not canonical v1"),
        (_set_protocol_seed_bool, "protocol is not canonical v1"),
        (_set_aggregate_rate_int, "aggregate is inconsistent with seed summaries"),
        (_set_aggregate_rate_negative_zero, "aggregate is inconsistent with seed summaries"),
        (_set_aggregate_seed_count_float, "aggregate is inconsistent with seed summaries"),
        (_set_aggregate_median_steps_int, "aggregate is inconsistent with seed summaries"),
        (_set_seed_nmse_int, "has invalid A NMSE"),
        (_set_phase_nmse_int, "prequential_nmse is invalid"),
        (_set_check_actual_int, "actual is inconsistent with raw evidence"),
        (_set_check_seed_count_actual_int, "actual is inconsistent with raw evidence"),
        (_set_check_threshold_negative_zero, "does not use the frozen comparison"),
        (_set_check_threshold_int, "does not use the frozen comparison"),
    ),
)
def test_rehashed_type_only_alias_is_refused(
    accepted_artifact: dict[str, Any],
    mutate: Callable[[dict[str, Any]], None],
    error_fragment: str,
) -> None:
    forged = copy.deepcopy(accepted_artifact)
    mutate(forged)
    _rehash(forged)

    validation = validate_recurring_feature_artifact(forged)

    assert not validation.valid
    assert not validation.accepted
    assert any(error_fragment in error for error in validation.errors), validation.errors


def test_rehashed_wrong_value_is_refused(accepted_artifact: dict[str, Any]) -> None:
    forged = copy.deepcopy(accepted_artifact)
    _scientific(forged)["aggregate"]["retained"]["all_critical_retention_rate"] = 0.5
    _rehash(forged)

    validation = validate_recurring_feature_artifact(forged)

    assert not validation.valid
    assert any(
        "aggregate is inconsistent with seed summaries" in error
        for error in validation.errors
    )


def test_rehashed_bool_check_actual_is_refused(accepted_artifact: dict[str, Any]) -> None:
    forged = copy.deepcopy(accepted_artifact)
    _check(forged, "canonical_protocol")["actual"] = True
    _rehash(forged)

    validation = validate_recurring_feature_artifact(forged)

    assert not validation.valid
    assert any("invalid numeric comparison" in error for error in validation.errors)


def test_exact_float_helpers_refuse_aliases() -> None:
    assert _exact_floats_match(1.0, 1.0)
    assert _exact_floats_match(0.0, 0.0)
    assert not _exact_floats_match(1, 1.0)
    assert not _exact_floats_match(1.0, 1)
    assert not _exact_floats_match(-0.0, 0.0)
    assert not _exact_floats_match(0.0, -0.0)
    assert not _exact_floats_match(True, 1.0)
    assert not _exact_floats_match(1.0, 2.0)
    assert _exact_finite_float(1.5) == 1.5
    assert _exact_finite_float(1) is None
    assert _exact_finite_float(True) is None


def test_canonical_payload_match_refuses_aliases() -> None:
    assert _canonical_payloads_match({"a": 1.0}, {"a": 1.0})
    assert not _canonical_payloads_match({"a": 1.0}, {"a": 1})
    assert not _canonical_payloads_match({"a": -0.0}, {"a": 0.0})
    assert not _canonical_payloads_match({"a": True}, {"a": 1})
    assert not _canonical_payloads_match({"a": 6}, {"a": 6.0})
    assert not _canonical_payloads_match({"a": 1.0}, {"a": 2.0})


def test_finite_number_benign_int_behaviour_is_preserved() -> None:
    assert _finite_number(1) == 1.0
    assert _finite_number(0) == 0.0
