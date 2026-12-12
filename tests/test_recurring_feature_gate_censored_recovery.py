"""Censored (never-recovered) phases must not vanish from recovery medians."""

import math

from alberta_framework.recurring_feature_gate import (
    TASK_PAIRS,
    RecurringFeatureSeedEvidence,
    RecurringFeatureVariantEvidence,
    TaskRecoveryEvidence,
)


def _variant(
    recoveries: tuple[TaskRecoveryEvidence, ...],
) -> RecurringFeatureVariantEvidence:
    seed = RecurringFeatureSeedEvidence(
        seed=0,
        final_heldout_nmse=(0.01, 0.01, 0.01, 1.0),
        active_pairs=TASK_PAIRS[:3],
        candidate_pairs=TASK_PAIRS,
        phase_evidence=(),
        task_recovery=recoveries,
        steps_seen=3600,
    )
    return RecurringFeatureVariantEvidence(
        name="retained",
        utility_retention_decay=0.999,
        seeds=(seed,),
    )


def test_majority_unrecovered_recurrences_make_median_infinite() -> None:
    variant = _variant(
        (
            TaskRecoveryEvidence(
                task="A", acquisition_steps=100, recurrence_steps=(40,)
            ),
            TaskRecoveryEvidence(
                task="B", acquisition_steps=100, recurrence_steps=(None,)
            ),
            TaskRecoveryEvidence(
                task="C", acquisition_steps=100, recurrence_steps=(None,)
            ),
        )
    )

    assert variant.median_acquisition_recovery_steps == 100.0
    # Two of three recurrences never recovered within their phase, so the
    # median recurrence is unrecovered too -- not the lone fast 40.
    assert math.isinf(variant.median_recurrence_recovery_steps)


def test_majority_unrecovered_acquisitions_make_median_infinite() -> None:
    variant = _variant(
        (
            TaskRecoveryEvidence(
                task="A", acquisition_steps=40, recurrence_steps=(30,)
            ),
            TaskRecoveryEvidence(
                task="B", acquisition_steps=None, recurrence_steps=(30,)
            ),
            TaskRecoveryEvidence(
                task="C", acquisition_steps=None, recurrence_steps=(30,)
            ),
        )
    )

    assert math.isinf(variant.median_acquisition_recovery_steps)
    assert variant.median_recurrence_recovery_steps == 30.0


def test_minority_unrecovered_recurrence_keeps_finite_median() -> None:
    variant = _variant(
        (
            TaskRecoveryEvidence(
                task="A", acquisition_steps=100, recurrence_steps=(40,)
            ),
            TaskRecoveryEvidence(
                task="B", acquisition_steps=100, recurrence_steps=(50,)
            ),
            TaskRecoveryEvidence(
                task="C", acquisition_steps=100, recurrence_steps=(None,)
            ),
        )
    )

    assert variant.median_recurrence_recovery_steps == 50.0
