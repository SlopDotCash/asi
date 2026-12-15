"""Surrogate identity strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.scale_robust_feature import PhaseWindowRecord

pytestmark = pytest.mark.unit


def _record(phase_name: str) -> PhaseWindowRecord:
    return PhaseWindowRecord(0, phase_name, 1, 0, None, None, 0, None, 0, None, 0)


def test_rejects_surrogate_phase_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _record("p\ud800")


def test_ordinary_still_accepted() -> None:
    assert _record("phase-a").phase_name == "phase-a"
