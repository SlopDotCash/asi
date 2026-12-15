"""Recurring gate decision blank failures."""

from __future__ import annotations

import pytest

from alberta_framework.recurring_feature_gate import RecurringFeatureGateDecision


def test_a_blank_failure_is_refused() -> None:
    for failure in ("", " ", "\t"):
        with pytest.raises(ValueError, match="failures"):
            RecurringFeatureGateDecision(accepted=False, summary="gate failed", failures=(failure,))
    decision = RecurringFeatureGateDecision(accepted=False, summary="gate failed", failures=("median below floor",))
    assert decision.failures == ("median below floor",)
