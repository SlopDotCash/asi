"""Hostile result/wall-clock/timestamp inputs for evidence artifact builders."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from alberta_framework.evaluation import ftl_decision_artifact as ftl
from alberta_framework.evaluation import recurring_feature_artifact as recurring
from alberta_framework.evaluation.ftl_decision_fidelity import DecisionFidelityReport
from alberta_framework.recurring_feature_gate import RecurringFeatureGateResult

_AWARE = datetime(2026, 1, 1, tzinfo=UTC)
_NAIVE = datetime(2026, 1, 1)


def _recurring_result() -> RecurringFeatureGateResult:
    return object.__new__(RecurringFeatureGateResult)


def _ftl_report() -> DecisionFidelityReport:
    return object.__new__(DecisionFidelityReport)


@pytest.mark.parametrize("hostile", [0, False, "result", [], {}])
def test_recurring_build_rejects_hostile_result(hostile) -> None:
    with pytest.raises(ValueError, match="result must be an exact RecurringFeatureGateResult"):
        recurring.build_recurring_feature_artifact(hostile, gate_wall_seconds=1.0)


@pytest.mark.parametrize("hostile", [0, False, "report", [], {}])
def test_ftl_build_rejects_hostile_report(hostile) -> None:
    with pytest.raises(ValueError, match="report must be an exact DecisionFidelityReport"):
        ftl.build_ftl_decision_artifact(hostile, evaluation_wall_seconds=1.0)


@pytest.mark.parametrize("hostile", [True, "1.0", None, float("nan"), float("inf"), -1.0, 10**400])
def test_recurring_build_rejects_hostile_wall_seconds(hostile) -> None:
    with pytest.raises(ValueError, match="gate_wall_seconds must be finite and non-negative"):
        recurring.build_recurring_feature_artifact(_recurring_result(), gate_wall_seconds=hostile)


@pytest.mark.parametrize("hostile", [True, "1.0", None, float("nan"), float("inf"), -1.0, 10**400])
def test_ftl_build_rejects_hostile_wall_seconds(hostile) -> None:
    with pytest.raises(ValueError, match="evaluation_wall_seconds must be finite and non-negative"):
        ftl.build_ftl_decision_artifact(_ftl_report(), evaluation_wall_seconds=hostile)


@pytest.mark.parametrize("hostile", ["2026-01-01", 0, _NAIVE])
def test_recurring_build_rejects_hostile_generated_at(hostile) -> None:
    with pytest.raises(ValueError, match="generated_at must be"):
        recurring.build_recurring_feature_artifact(
            _recurring_result(), gate_wall_seconds=1.0, generated_at=hostile
        )


@pytest.mark.parametrize("hostile", ["2026-01-01", 0, _NAIVE])
def test_ftl_build_rejects_hostile_generated_at(hostile) -> None:
    with pytest.raises(ValueError, match="generated_at must be"):
        ftl.build_ftl_decision_artifact(
            _ftl_report(), evaluation_wall_seconds=1.0, generated_at=hostile
        )


def test_write_rejects_hostile_inputs_before_touching_path(tmp_path) -> None:
    output = tmp_path / "evidence.json"
    with pytest.raises(ValueError, match="result must be an exact"):
        recurring.write_recurring_feature_artifact(output, 0, gate_wall_seconds=1.0)
    with pytest.raises(ValueError, match="report must be an exact"):
        ftl.write_ftl_decision_artifact(output, 0, evaluation_wall_seconds=1.0)
    with pytest.raises(ValueError, match="evaluation_wall_seconds must be"):
        ftl.write_ftl_decision_artifact(
            output, _ftl_report(), evaluation_wall_seconds=True, generated_at=_AWARE
        )
    assert not output.exists()
