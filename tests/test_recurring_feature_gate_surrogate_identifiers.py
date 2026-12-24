"""recurring_feature_gate surrogate decision text must fail closed."""

from __future__ import annotations

import pytest

from alberta_framework.recurring_feature_gate import RecurringFeatureGateDecision

pytestmark = pytest.mark.unit


def test_rejects_surrogate_summary() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        RecurringFeatureGateDecision(
            accepted=True, summary="passed\ud800", failures=()
        )


def test_rejects_surrogate_failure() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        RecurringFeatureGateDecision(
            accepted=False, summary="failed", failures=("check\udfff",)
        )


def test_ordinary_decision_accepted() -> None:
    decision = RecurringFeatureGateDecision(
        accepted=False, summary="failed", failures=("check",)
    )
    assert decision.failures == ("check",)
