"""Surrogate open-protocol identifiers must fail closed as build errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matched_open_protocol import (
    ForagerMatchedOpenProtocolBuildError,
    MatchedCurrentRuntimeQualification,
)

pytestmark = pytest.mark.unit

_DIGEST = "0123456789abcdef" * 4


def _runtime(identity: str) -> MatchedCurrentRuntimeQualification:
    return MatchedCurrentRuntimeQualification(
        image_sha256=_DIGEST,
        runtime_profile_sha256=_DIGEST[::-1],
        executor_qualification_receipt_sha256="fedcba9876543210" * 4,
        qualification_trust_anchor_identity=identity,
    )


def test_rejects_surrogate_trust_anchor_identity() -> None:
    with pytest.raises(
        ForagerMatchedOpenProtocolBuildError, match="must be valid UTF-8"
    ):
        _runtime("anchor\ud800")


def test_rejects_surrogate_spec_text() -> None:
    from alberta_framework.benchmarks.forager_matched_open_protocol import (
        _require_spec_text,
    )

    with pytest.raises(
        ForagerMatchedOpenProtocolBuildError, match="must be valid UTF-8"
    ):
        _require_spec_text("candidate\ud800", "candidate_id")


def test_ordinary_identity_accepted() -> None:
    assert _runtime("anchor").qualification_trust_anchor_identity == "anchor"
