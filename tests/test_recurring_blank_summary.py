"""Recurring gate decision blank summaries."""

from __future__ import annotations

import pytest

from alberta_framework.recurring_feature_gate import RecurringFeatureGateDecision


def test_a_blank_summary_is_refused() -> None:
    for summary in ("", " ", "\t"):
        with pytest.raises(ValueError, match="summary"):
            RecurringFeatureGateDecision(accepted=True, summary=summary, failures=())
    decision = RecurringFeatureGateDecision(accepted=True, summary="all gates passed", failures=())
    assert decision.summary == "all gates passed"
