"""Acceptance records must not credit contradictory pass evidence.

``AcceptanceEvidence`` only required a finite ``actual`` when ``passed`` was
True, so a record could claim ``passed=True`` for ``actual=0.0`` against a
``>= 5.0`` threshold, and ``AcceptanceResult`` never tied its aggregate
``passed`` flag to the checks it carries (an empty check tuple with
``passed=True`` was also credited, despite the "acceptance never skips"
contract). The builders in ``evaluate_acceptance`` compute both correctly;
this closes the public record boundary.
"""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.continual_multiagent import (
    AcceptanceEvidence,
    AcceptanceResult,
)

pytestmark = pytest.mark.unit


def _check(**overrides: object) -> AcceptanceEvidence:
    payload: dict[str, object] = {
        "name": "probe",
        "passed": True,
        "actual": 9.0,
        "comparator": ">=",
        "threshold": 5.0,
        "detail": "probe detail",
    }
    payload.update(overrides)
    return AcceptanceEvidence(**payload)  # type: ignore[arg-type]


def test_evidence_refuses_passed_below_minimum_threshold() -> None:
    with pytest.raises(ValueError, match="passed must match the comparator outcome"):
        _check(actual=0.0)


def test_evidence_refuses_failed_above_minimum_threshold() -> None:
    with pytest.raises(ValueError, match="passed must match the comparator outcome"):
        _check(passed=False)


def test_evidence_refuses_unknown_comparator() -> None:
    with pytest.raises(ValueError, match="comparator must be"):
        _check(comparator="==", actual=5.0)


def test_evidence_keeps_consistent_records() -> None:
    assert _check().passed is True
    assert _check(passed=False, actual=0.0).passed is False
    assert _check(passed=False, actual=float("nan")).passed is False
    assert _check(comparator="<=", actual=5.0).passed is True
    with pytest.raises(ValueError, match="finite actual"):
        _check(actual=float("nan"))


def test_result_refuses_passed_with_failed_check() -> None:
    with pytest.raises(ValueError, match="conjunction of check outcomes"):
        AcceptanceResult(passed=True, checks=(_check(passed=False, actual=0.0),))


def test_result_refuses_empty_checks() -> None:
    with pytest.raises(ValueError, match="checks must be non-empty"):
        AcceptanceResult(passed=True, checks=())


def test_result_keeps_consistent_records() -> None:
    assert AcceptanceResult(passed=True, checks=(_check(),)).passed is True
    result = AcceptanceResult(
        passed=False, checks=(_check(), _check(passed=False, actual=0.0))
    )
    assert result.passed is False
    assert len(result.failures) == 1
