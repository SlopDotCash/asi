"""Surrogate identity strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation.continual_ia import IAAcceptanceEvidence

pytestmark = pytest.mark.unit


def test_rejects_surrogate_evidence_name() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        IAAcceptanceEvidence("n\ud800", "primary", True, 1.0, ">=", 0.5, "d")


def test_ordinary_still_accepted() -> None:
    evidence = IAAcceptanceEvidence("n", "primary", True, 1.0, ">=", 0.5, "d")
    assert evidence.name == "n"
