"""A run where no seed recovers must record a rejection, not crash.

``recovery_steps=None`` is a schema-valid outcome (the task never recovered
within its phase). When every retained seed is in that state, the paired
acquisition-minus-recurrence interval has no differences to bootstrap; the
artifact builder and the validator's aggregate recomputation must report the
interval as ``None`` (like the recovery medians already do) so the failed run
can be preserved and rejected through the existing acceptance checks.
"""

from __future__ import annotations

import pytest

import alberta_framework.evaluation.recurring_feature_artifact as artifact_module
from alberta_framework.recurring_feature_gate import (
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

pytestmark = pytest.mark.unit


def _seed_evidence() -> RecurringFeatureSeedEvidence:
    occurrences: dict[str, int] = {}
    phases = []
    for index, task in enumerate(PHASE_TASKS):
        occurrences[task] = occurrences.get(task, 0) + 1
        phases.append(
            PhaseEvidence(
                phase_index=index,
                task=task,
                occurrence=occurrences[task],
                prequential_nmse=0.5,
                recovery_steps=None,
            )
        )
    task_recovery = tuple(
        TaskRecoveryEvidence(
            task=task,
            acquisition_steps=None,
            recurrence_steps=tuple(None for phase in phases if phase.task == task)[1:],
        )
        for task in TASK_NAMES
    )
    return RecurringFeatureSeedEvidence(
        seed=30,
        final_heldout_nmse=(0.5, 0.5, 0.5, 0.5),
        active_pairs=TASK_PAIRS[:3],
        candidate_pairs=tuple(sorted(artifact_module._FROZEN_CANDIDATE_PAIRS)),
        phase_evidence=tuple(phases),
        task_recovery=task_recovery,
        steps_seen=3600,
    )


def _variant_record() -> dict[str, object]:
    occurrences: dict[str, int] = {}
    phases: list[dict[str, object]] = []
    for index, task in enumerate(PHASE_TASKS):
        occurrences[task] = occurrences.get(task, 0) + 1
        phases.append(
            {
                "phase_index": index,
                "task": task,
                "occurrence": occurrences[task],
                "prequential_nmse": 0.5,
                "recovery_steps": None,
            }
        )
    task_recovery = [
        {
            "task": task,
            "acquisition_steps": None,
            "recurrence_steps": [None] * (occurrences[task] - 1),
        }
        for task in TASK_NAMES
    ]
    return {
        "final_heldout_nmse": {task: 0.5 for task in TASK_NAMES},
        "active_pairs": [list(pair) for pair in TASK_PAIRS[:3]],
        "candidate_pairs": [list(pair) for pair in sorted(artifact_module._FROZEN_CANDIDATE_PAIRS)],
        "critical_pairs_retained": [True, True, True],
        "retained_all_critical_pairs": True,
        "obsolete_pair_evicted_from_active_bank": True,
        "obsolete_pair_remains_in_candidate_archive": True,
        "candidate_archive_is_exhaustive_all_pairs": True,
        "steps_seen": 3600,
        "phase_evidence": phases,
        "task_recovery": task_recovery,
    }


def test_builder_paired_effects_report_none_interval_without_recovery() -> None:
    protocol = RecurringFeatureProtocol()
    seed = _seed_evidence()
    result = RecurringFeatureGateResult(
        protocol=protocol,
        memory_budget=FeatureMemoryBudget(
            active_pair_slots=protocol.active_pair_budget,
            candidate_pair_slots=protocol.candidate_pair_budget,
            output_heads=protocol.output_heads,
        ),
        retained=RecurringFeatureVariantEvidence(
            name="retained",
            utility_retention_decay=protocol.retained_utility_decay,
            seeds=(seed,),
        ),
        no_retention=RecurringFeatureVariantEvidence(
            name="no_retention",
            utility_retention_decay=None,
            seeds=(seed,),
        ),
    )

    effects = artifact_module._paired_effect_payload(result)

    assert effects["retained_acquisition_minus_recurrence_steps"] is None


def test_recomputed_aggregate_reports_none_interval_without_recovery() -> None:
    errors: list[str] = []
    aggregate = artifact_module._recomputed_aggregate(
        [30],
        {"retained": [_variant_record()], "no_retention": [_variant_record()]},
        errors,
    )

    assert errors == []
    assert aggregate is not None
    retained = aggregate["retained"]
    assert isinstance(retained, dict)
    assert retained["median_acquisition_recovery_steps"] is None
    assert retained["median_recurrence_recovery_steps"] is None
    effects = aggregate["paired_effects"]
    assert isinstance(effects, dict)
    assert effects["retained_acquisition_minus_recurrence_steps"] is None
