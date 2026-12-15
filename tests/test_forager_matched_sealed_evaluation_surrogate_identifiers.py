"""Surrogate trust-anchor identity must fail closed as a campaign error."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matched_sealed_evaluation_campaign import (
    ForagerMatchedSealedEvaluationCampaignError,
    _validate_mutation_pins,
)

pytestmark = pytest.mark.unit


def _validate(identity: str) -> None:
    _validate_mutation_pins(
        expected_trust_anchor_identity=identity,
        expected_seal_manifest_payload_sha256="0" * 64,
        expected_open_verification_subject_sha256="1" * 64,
    )


def test_rejects_surrogate_identity() -> None:
    with pytest.raises(
        ForagerMatchedSealedEvaluationCampaignError, match="must be valid UTF-8"
    ):
        _validate("anchor\ud800")


def test_rejects_low_surrogate_identity() -> None:
    with pytest.raises(
        ForagerMatchedSealedEvaluationCampaignError, match="must be valid UTF-8"
    ):
        _validate("anchor\udfff")


def test_ordinary_identity_accepted() -> None:
    _validate("anchor")
