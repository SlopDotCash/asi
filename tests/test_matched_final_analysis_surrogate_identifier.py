"""Surrogate identifiers must fail closed as ForagerMatchedFinalAnalysisError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matched_final_analysis import (
    ForagerMatchedFinalAnalysisError,
    _require_identifier,
)

pytestmark = pytest.mark.unit


def test_rejects_surrogate_identifier() -> None:
    with pytest.raises(ForagerMatchedFinalAnalysisError, match="must be valid UTF-8"):
        _require_identifier("id\ud800", "candidate_id")


def test_ordinary_identifier_accepted() -> None:
    assert _require_identifier("id", "candidate_id") == "id"
