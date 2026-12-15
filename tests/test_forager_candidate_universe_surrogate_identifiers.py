"""Surrogate artifact identifiers must fail closed as universe errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matched_candidate_universe import (
    BoundJsonArtifact,
    ForagerMatchedCandidateUniverseError,
)

pytestmark = pytest.mark.unit

_SHA = "a" * 64


def test_rejects_surrogate_role() -> None:
    with pytest.raises(
        ForagerMatchedCandidateUniverseError, match="must be valid UTF-8"
    ):
        BoundJsonArtifact(role="role\ud800", path="artifact.json", sha256=_SHA)


def test_rejects_surrogate_path() -> None:
    with pytest.raises(
        ForagerMatchedCandidateUniverseError, match="must be valid UTF-8"
    ):
        BoundJsonArtifact(role="role", path="artifact\ud800.json", sha256=_SHA)


def test_ordinary_artifact_accepted() -> None:
    assert BoundJsonArtifact(role="role", path="a.json", sha256=_SHA).role == "role"
