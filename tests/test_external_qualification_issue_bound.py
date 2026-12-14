"""Regression: qualification-plan issue ids stay in the signed-int32 domain."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.external_qualification import (
    COMMON_GATES,
    ExternalQualificationPlan,
    qualification_plan,
)

pytestmark = pytest.mark.unit


def test_plan_rejects_issue_above_signed_int32() -> None:
    with pytest.raises(ValueError, match="signed int32"):
        ExternalQualificationPlan(
            2**31, "lane", ("paper",), (), COMMON_GATES
        )


def test_lookup_rejects_issue_above_signed_int32() -> None:
    with pytest.raises(ValueError, match="signed int32"):
        qualification_plan(10**30)
