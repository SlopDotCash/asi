"""Derived-field consistency for recurring IPMNIST retention records.

The summary/score/metrics dataclasses store fields that are deterministic
functions of their other fields.  Construction must refuse records whose
derived fields disagree with their own inputs, since no trace or sentinel
snapshot could have produced them.
"""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.recurring_ipmnist_retention import (
    PhaseOnlineSummary,
    RecurrenceRetentionMetrics,
    SentinelProbeScore,
)

pytestmark = pytest.mark.unit


def _phase_summary(**overrides: object) -> PhaseOnlineSummary:
    fields: dict[str, object] = {
        "phase_index": 0,
        "permutation_id": "perm.v1",
        "exposure_index": 0,
        "observation_count": 1000,
        "mean_pre_update_online_accuracy": 0.85,
        "online_mistakes": 150,
        "mean_post_update_one_step_plasticity": 0.05,
    }
    fields.update(overrides)
    return PhaseOnlineSummary(**fields)  # type: ignore[arg-type]


def _sentinel_score(**overrides: object) -> SentinelProbeScore:
    fields: dict[str, object] = {
        "phase_index": 0,
        "checkpoint_step": 1000,
        "permutation_id": "perm.v1",
        "exposure_index": 0,
        "sentinel_set_id": "sentinel.v1",
        "sentinel_case_count": 100,
        "correct_count": 85,
        "accuracy": 0.85,
        "learner_state_sha256": "a" * 64,
    }
    fields.update(overrides)
    return SentinelProbeScore(**fields)  # type: ignore[arg-type]


def _recurrence(**overrides: object) -> RecurrenceRetentionMetrics:
    fields: dict[str, object] = {
        "permutation_id": "perm.v1",
        "first_exposure_index": 0,
        "revisit_exposure_index": 1,
        "relearning_window": 200,
        "acquisition_end_sentinel_accuracy": 0.85,
        "peak_before_revisit_sentinel_accuracy": 0.85,
        "pre_revisit_sentinel_accuracy": 0.70,
        "retention_change_from_acquisition": -0.15,
        "peak_to_revisit_forgetting": 0.15,
        "revisit_end_sentinel_accuracy": 0.90,
        "revisit_recovery": 0.20,
        "first_exposure_leading_pre_update_accuracy": 0.40,
        "revisit_leading_pre_update_accuracy": 0.60,
        "first_exposure_leading_mistakes": 120,
        "revisit_leading_mistakes": 80,
        "relearning_savings_mistakes": 40,
        "relearning_savings_accuracy": 0.20,
        "first_exposure_leading_one_step_plasticity": 0.05,
        "revisit_leading_one_step_plasticity": 0.04,
    }
    fields.update(overrides)
    return RecurrenceRetentionMetrics(**fields)  # type: ignore[arg-type]


def test_consistent_records_still_construct() -> None:
    assert _phase_summary().online_mistakes == 150
    assert _sentinel_score().accuracy == 0.85
    assert _recurrence().relearning_savings_mistakes == 40


def test_phase_summary_rejects_mistakes_above_observation_count() -> None:
    with pytest.raises(ValueError, match="online_mistakes must not exceed"):
        _phase_summary(online_mistakes=1001, mean_pre_update_online_accuracy=0.0)


def test_phase_summary_rejects_accuracy_disagreeing_with_mistakes() -> None:
    # 150 mistakes in 1000 binary outcomes is exactly 0.85 accuracy, not 1.0.
    with pytest.raises(ValueError, match="must reconstruct from online_mistakes"):
        _phase_summary(mean_pre_update_online_accuracy=1.0)


def test_sentinel_score_rejects_correct_above_case_count() -> None:
    with pytest.raises(ValueError, match="correct_count must not exceed"):
        _sentinel_score(correct_count=101, accuracy=1.0)


def test_sentinel_score_rejects_accuracy_disagreeing_with_counts() -> None:
    with pytest.raises(ValueError, match="accuracy must reconstruct"):
        _sentinel_score(accuracy=0.5)


def test_recurrence_rejects_inconsistent_derived_fields() -> None:
    with pytest.raises(ValueError, match="retention_change_from_acquisition"):
        _recurrence(retention_change_from_acquisition=0.99)
    with pytest.raises(ValueError, match="peak_to_revisit_forgetting"):
        _recurrence(peak_to_revisit_forgetting=0.0)
    with pytest.raises(ValueError, match="revisit_recovery"):
        _recurrence(revisit_recovery=-0.5)
    with pytest.raises(ValueError, match="relearning_savings_accuracy"):
        _recurrence(relearning_savings_accuracy=0.0)
    with pytest.raises(ValueError, match="relearning_savings_mistakes"):
        _recurrence(relearning_savings_mistakes=41)


def test_recurrence_rejects_impossible_counts_and_peak() -> None:
    with pytest.raises(ValueError, match="must not exceed relearning_window"):
        _recurrence(
            first_exposure_leading_mistakes=201,
            first_exposure_leading_pre_update_accuracy=0.0,
        )
    with pytest.raises(
        ValueError, match="first_exposure_leading_pre_update_accuracy"
    ):
        _recurrence(first_exposure_leading_pre_update_accuracy=0.41)
    # The peak is a max over snapshots that include acquisition-end and
    # pre-revisit, so it cannot sit below either.
    with pytest.raises(ValueError, match="peak_before_revisit"):
        _recurrence(
            peak_before_revisit_sentinel_accuracy=0.60,
            peak_to_revisit_forgetting=0.0,
        )
    with pytest.raises(ValueError, match="revisit_exposure_index"):
        _recurrence(revisit_exposure_index=0)
