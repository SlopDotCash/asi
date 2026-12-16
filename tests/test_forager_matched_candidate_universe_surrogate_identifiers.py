"""candidate-universe surrogate strings must fail closed as validation errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matched_candidate_universe import (
    ForagerMatchedCandidateUniverseError,
    _require_exact_str,
)

pytestmark = pytest.mark.unit


def test_rejects_surrogate_value() -> None:
    with pytest.raises(ForagerMatchedCandidateUniverseError, match="must be valid UTF-8"):
        _require_exact_str("role\ud800", "role")


def test_rejects_surrogate_path() -> None:
    with pytest.raises(ForagerMatchedCandidateUniverseError, match="must be valid UTF-8"):
        _require_exact_str("role", "role\udfff")


def test_ordinary_string_accepted() -> None:
    assert _require_exact_str("role", "role") == "role"
