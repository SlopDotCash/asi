import pytest

from alberta_framework.evaluation import ftl_decision_artifact, recurring_feature_artifact
from alberta_framework.evaluation.ftl_decision_artifact import (
    _operational_payload as ftl_operational_payload,
)
from alberta_framework.evaluation.recurring_feature_artifact import (
    _operational_payload as recurring_operational_payload,
)

HUGE = 10**400


@pytest.mark.parametrize("value", [HUGE, -HUGE])
def test_ftl_huge_int_wall_seconds_raise_value_error(value):
    with pytest.raises(
        ValueError, match="evaluation_wall_seconds must be finite and non-negative"
    ):
        ftl_operational_payload(evaluation_wall_seconds=value, generated_at=None)


@pytest.mark.parametrize("value", [HUGE, -HUGE])
def test_recurring_huge_int_wall_seconds_raise_value_error(value):
    with pytest.raises(
        ValueError, match="gate_wall_seconds must be finite and non-negative"
    ):
        recurring_operational_payload(gate_wall_seconds=value, generated_at=None)


def test_ordinary_int_wall_seconds_still_accepted(monkeypatch):
    for module in (ftl_decision_artifact, recurring_feature_artifact):
        monkeypatch.setattr(module, "_runtime_provenance", lambda: {})
        monkeypatch.setattr(module, "_git_head", lambda: None)
        monkeypatch.setattr(module, "_git_dirty", lambda: False)
    assert ftl_operational_payload(evaluation_wall_seconds=2, generated_at=None)[
        "evaluation_wall_seconds"
    ] == 2
    assert recurring_operational_payload(gate_wall_seconds=2, generated_at=None)[
        "gate_wall_seconds"
    ] == 2
