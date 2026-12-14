"""Finite huge NMSE medians must not overflow into the inf sentinel."""

from __future__ import annotations

import math

from alberta_framework.recurring_feature_gate import (
    RecurringFeatureSeedEvidence,
    RecurringFeatureVariantEvidence,
)

HUGE = 1e308


def _seed(seed: int, nmse: tuple[float, ...]) -> RecurringFeatureSeedEvidence:
    return RecurringFeatureSeedEvidence(
        seed=seed,
        final_heldout_nmse=nmse,
        active_pairs=(),
        candidate_pairs=(),
        phase_evidence=(),
        task_recovery=(),
        steps_seen=0,
    )


def _variant(*nmse: tuple[float, ...]) -> RecurringFeatureVariantEvidence:
    return RecurringFeatureVariantEvidence(
        name="retained",
        utility_retention_decay=None,
        seeds=tuple(_seed(index, values) for index, values in enumerate(nmse)),
    )


def test_median_nmse_finite_at_float64_extremes() -> None:
    # statistics.median([HUGE, HUGE]) averages as (a + b) / 2 == inf,
    # reclassifying finite evidence as the unrecovered sentinel.
    variant = _variant((HUGE, HUGE, HUGE, HUGE), (HUGE, HUGE, HUGE, HUGE))
    assert variant.median_critical_heldout_nmse == HUGE
    assert variant.median_heldout_nmse_by_task == (HUGE, HUGE, HUGE, HUGE)
    assert variant.maximum_critical_task_median_nmse == HUGE
    assert variant.median_obsolete_heldout_nmse == HUGE


def test_median_nmse_ordinary_and_genuine_inf_unchanged() -> None:
    variant = _variant((1.0, 2.0, 3.0, 4.0), (3.0, 4.0, 5.0, 6.0))
    assert variant.median_heldout_nmse_by_task == (2.0, 3.0, 4.0, 5.0)
    assert variant.median_obsolete_heldout_nmse == 5.0
    unrecovered = _variant((math.inf,) * 4, (HUGE,) * 4)
    assert unrecovered.median_heldout_nmse_by_task == (math.inf,) * 4
