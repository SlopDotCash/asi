"""Derived FeatureMemoryBudget slot totals stay in signed int32."""

from __future__ import annotations

import pytest

from alberta_framework.recurring_feature_gate import FeatureMemoryBudget

_INT32_MAX = 2**31 - 1


@pytest.mark.parametrize(
    ("active", "candidate", "heads"),
    [
        (_INT32_MAX, 1, 1),  # pair total leaves int32
        (2**30, 1, 2),  # output-weight total leaves int32
        (_INT32_MAX, _INT32_MAX, _INT32_MAX),
    ],
)
def test_derived_budget_overflow_is_refused(active: int, candidate: int, heads: int) -> None:
    with pytest.raises(ValueError, match="derived memory budget slots"):
        FeatureMemoryBudget(
            active_pair_slots=active,
            candidate_pair_slots=candidate,
            output_heads=heads,
        )


def test_ordinary_budget_totals_are_unchanged() -> None:
    budget = FeatureMemoryBudget(
        active_pair_slots=3,
        candidate_pair_slots=15,
        output_heads=4,
    )
    assert budget.total_pair_slots == 18
    assert budget.active_output_weight_slots == 12
    assert budget.candidate_output_weight_slots == 60
    assert budget.total_output_weight_slots == 72
