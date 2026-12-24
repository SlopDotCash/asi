"""Surrogate campaign identifiers must fail closed as campaign errors."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.benchmarks.forager_matched_campaign import (
    CampaignStatus,
    ForagerMatchedCampaignError,
)

pytestmark = pytest.mark.unit


def _status(**overrides: object) -> CampaignStatus:
    kwargs: dict[str, object] = dict(
        output_root=Path("/tmp/campaign"),
        state="running",
        completed_cells=0,
        total_cells=1,
        next_candidate_id="candidate",
        next_seed=0,
        protocol_sha256="a" * 64,
        qualification_manifest_sha256="b" * 64,
        plan_sha256="c" * 64,
        live_runtime_identity_sha256="d" * 64,
        score_evidence_sha256=None,
        verification_subject_sha256=None,
    )
    kwargs.update(overrides)
    return CampaignStatus(**kwargs)  # type: ignore[arg-type]


def test_rejects_surrogate_state() -> None:
    with pytest.raises(ForagerMatchedCampaignError, match="must be valid UTF-8"):
        _status(state="run\ud800")


def test_rejects_surrogate_next_candidate_id() -> None:
    with pytest.raises(ForagerMatchedCampaignError, match="must be valid UTF-8"):
        _status(next_candidate_id="cand\ud800")


def test_ordinary_status_accepted() -> None:
    assert _status().state == "running"
