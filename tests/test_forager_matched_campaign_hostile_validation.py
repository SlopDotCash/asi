"""Hostile input and boundary validation for Forager matched campaign records."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.benchmarks.forager_matched_campaign import (
    CampaignStatus,
    CompletedCampaignBundle,
    ForagerMatchedCampaignError,
    _CellScan,
)
from alberta_framework.benchmarks.forager_matched_executor import SeedExecutionArtifacts


def test_campaign_status_valid_construction() -> None:
    status = CampaignStatus(
        output_root=Path("campaign/output"),
        state="running",
        completed_cells=5,
        total_cells=10,
        next_candidate_id="cand_1",
        next_seed=12345,
        protocol_sha256="a" * 64,
        qualification_manifest_sha256="b" * 64,
        plan_sha256="c" * 64,
        live_runtime_identity_sha256="d" * 64,
        score_evidence_sha256="e" * 64,
        verification_subject_sha256="f" * 64,
    )
    assert status.state == "running"
    assert status.completed_cells == 5
    assert status.total_cells == 10


def test_campaign_status_rejects_invalid_inputs() -> None:
    with pytest.raises(ForagerMatchedCampaignError, match="output_root must be a Path"):
        CampaignStatus(
            output_root="campaign/output",  # type: ignore[arg-type]
            state="running",
            completed_cells=5,
            total_cells=10,
            next_candidate_id=None,
            next_seed=None,
            protocol_sha256="a" * 64,
            qualification_manifest_sha256="b" * 64,
            plan_sha256="c" * 64,
            live_runtime_identity_sha256="d" * 64,
            score_evidence_sha256=None,
            verification_subject_sha256=None,
        )

    with pytest.raises(
        ForagerMatchedCampaignError, match="completed_cells cannot exceed total_cells"
    ):
        CampaignStatus(
            output_root=Path("campaign/output"),
            state="running",
            completed_cells=15,
            total_cells=10,
            next_candidate_id=None,
            next_seed=None,
            protocol_sha256="a" * 64,
            qualification_manifest_sha256="b" * 64,
            plan_sha256="c" * 64,
            live_runtime_identity_sha256="d" * 64,
            score_evidence_sha256=None,
            verification_subject_sha256=None,
        )

    with pytest.raises(ForagerMatchedCampaignError, match="protocol_sha256 must be a 64-character"):
        CampaignStatus(
            output_root=Path("campaign/output"),
            state="running",
            completed_cells=5,
            total_cells=10,
            next_candidate_id=None,
            next_seed=None,
            protocol_sha256="invalid",
            qualification_manifest_sha256="b" * 64,
            plan_sha256="c" * 64,
            live_runtime_identity_sha256="d" * 64,
            score_evidence_sha256=None,
            verification_subject_sha256=None,
        )


def test_completed_campaign_bundle_validation() -> None:
    with pytest.raises(ForagerMatchedCampaignError, match="output_root must be a Path"):
        CompletedCampaignBundle(
            output_root="invalid/path",  # type: ignore[arg-type]
            protocol=None,  # type: ignore[arg-type]
            plan=None,  # type: ignore[arg-type]
            live_runtime=None,  # type: ignore[arg-type]
            candidate_ids=("cand_1",),
            active_seeds=(1, 2),
            schedule={},
            seed_artifacts={},
            execution_receipt_index=None,  # type: ignore[arg-type]
            score_evidence=None,  # type: ignore[arg-type]
            verification_request=None,  # type: ignore[arg-type]
            completion_summary={},
            final_file_sha256={},
        )


def _legal_cell_scan(**overrides: object) -> _CellScan:
    payload: dict[str, object] = {
        "artifact": None,
        "completed_attempt": None,
        "raw_binding_sha256": None,
        "bundle_sha256": None,
        "resumable_attempt": None,
        "resumable_binding": None,
        "next_attempt_number": 1,
        "pointer_present": False,
        "retained_raw_bytes": 0,
    }
    payload.update(overrides)
    return _CellScan(**payload)  # type: ignore[arg-type]


def _legal_artifact() -> SeedExecutionArtifacts:
    return SeedExecutionArtifacts(
        candidate_id="isolated_ppo",
        seed=2_200_001,
        score=1.25,
        live_runtime_identity_sha256="c" * 64,
        raw_artifact={"kind": "raw"},
        trace_artifact={"kind": "trace"},
        scoring_record={"kind": "score"},
    )


def test_cell_scan_legal_empty_and_completed_shapes() -> None:
    empty = _legal_cell_scan()
    assert empty.next_attempt_number == 1
    assert empty.pointer_present is False
    assert empty.retained_raw_bytes == 0
    completed = _legal_cell_scan(
        artifact=_legal_artifact(),
        completed_attempt=Path("attempts/attempt-001"),
        raw_binding_sha256="a" * 64,
        bundle_sha256="b" * 64,
        next_attempt_number=2,
        pointer_present=True,
        retained_raw_bytes=1024,
    )
    assert completed.pointer_present is True
    assert completed.next_attempt_number == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("next_attempt_number", True),
        ("next_attempt_number", False),
        ("next_attempt_number", 0),
        ("retained_raw_bytes", True),
        ("retained_raw_bytes", False),
        ("retained_raw_bytes", -1),
        ("pointer_present", 1),
        ("pointer_present", 0),
        ("completed_attempt", "attempts/attempt-001"),
        ("raw_binding_sha256", "not-a-digest"),
        ("resumable_binding", ["not-a-mapping"]),
    ],
)
def test_cell_scan_rejects_bool_attempt_and_byte_identities(
    field: str, value: object
) -> None:
    with pytest.raises(ForagerMatchedCampaignError, match=field):
        _legal_cell_scan(**{field: value})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"completed_attempt": Path("attempt-001")}, "completed cell fields"),
        ({"resumable_attempt": Path("attempt-001")}, "resumable cell fields"),
        ({"pointer_present": True}, "completion pointer"),
        (
            {
                "artifact": _legal_artifact(),
                "completed_attempt": Path("attempt-001"),
                "raw_binding_sha256": "a" * 64,
                "bundle_sha256": "b" * 64,
                "resumable_attempt": Path("attempt-002"),
                "resumable_binding": {},
            },
            "both completed and resumable",
        ),
    ],
)
def test_cell_scan_rejects_incoherent_state(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ForagerMatchedCampaignError, match=message):
        _legal_cell_scan(**overrides)


def test_plain_refuses_negative_zero() -> None:
    from alberta_framework.benchmarks.forager_matched_campaign import _plain

    with pytest.raises(ForagerMatchedCampaignError, match="negative zero"):
        _plain(-0.0)
    with pytest.raises(ForagerMatchedCampaignError, match="negative zero"):
        _plain({"a": [1, -0.0]})
    assert _plain(0.0) == 0.0
    assert _plain({"a": [1, 0.0]}) == {"a": [1, 0.0]}


def test_canonical_bytes_refuse_negative_zero() -> None:
    from alberta_framework.benchmarks.forager_matched_campaign import (
        canonical_json_bytes,
    )

    with pytest.raises(ForagerMatchedCampaignError):
        canonical_json_bytes({"m": -0.0})
    assert canonical_json_bytes({"m": 0.0}) == b'{"m":0.0}'


def test_parse_finite_json_float_refuses_negative_zero() -> None:
    from alberta_framework.benchmarks.forager_matched_campaign import (
        _parse_finite_json_float,
    )

    for text in ("-0.0", "-0e5", "-0E-3"):
        with pytest.raises(ForagerMatchedCampaignError, match="negative-zero"):
            _parse_finite_json_float(text)
    assert _parse_finite_json_float("0.0") == 0.0
    assert _parse_finite_json_float("1.5") == 1.5
