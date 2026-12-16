"""Exact-binding regression tests for Forager matched campaign records.

Persisted campaign artifacts bind to rebuilt or required values.  Plain
``==`` admits respelled leaves (``True == 1``, ``1.0 == 1``, ``0 == False``),
so these tests pin every binding compare to exact JSON identity: genuine
records pass unchanged and respelled ones fail closed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from alberta_framework.benchmarks.forager_matched_campaign import (
    MATCHED_ATTEMPT_FAILURE_SCHEMA_VERSION,
    ForagerMatchedCampaignError,
    _completion_summary,
    _exactly_equal_json,
    _expect_artifact,
    _publish_json_pair,
    _validate_completion_summary_common,
    _validate_failures,
    _validate_open_completion_summary,
    canonical_json_bytes,
)


def _fake_context() -> Any:
    protocol = SimpleNamespace(
        stage="open_tuning",
        protocol_sha256="a" * 64,
        active_seeds=(100, 101),
    )
    plan = SimpleNamespace(
        plan_sha256="b" * 64,
        source_manifest_sha256="c" * 64,
        executor_manifest_sha256="d" * 64,
    )
    rebuilt = SimpleNamespace(
        protocol=protocol,
        bundle=SimpleNamespace(manifest_sha256="e" * 64),
        plan=plan,
        candidate_ids=("cand_1", "cand_2", "cand_3"),
    )
    return SimpleNamespace(
        rebuilt=rebuilt,
        live_runtime=SimpleNamespace(identity_sha256="f" * 64),
    )


def _fake_evidence() -> tuple[Any, Any, Any]:
    return (
        SimpleNamespace(payload_sha256="1" * 64),
        SimpleNamespace(payload_sha256="2" * 64),
        SimpleNamespace(verification_subject_sha256="3" * 64),
    )


def _genuine_summary() -> dict[str, Any]:
    context = _fake_context()
    receipt_index, score_evidence, request = _fake_evidence()
    return _completion_summary(context, receipt_index, score_evidence, request)


def test_exactly_equal_json_distinguishes_respellings() -> None:
    assert _exactly_equal_json({"a": [1, True, 0.0]}, {"a": [1, True, 0.0]})
    assert _exactly_equal_json("x", "x")
    assert not _exactly_equal_json(True, 1)
    assert not _exactly_equal_json(1.0, 1)
    assert not _exactly_equal_json(0, False)
    assert not _exactly_equal_json(-0.0, 0.0)
    assert not _exactly_equal_json({"seeds": [100.0]}, {"seeds": [100]})
    assert not _exactly_equal_json(float("nan"), float("nan"))


def test_expect_artifact_accepts_genuine_pair(tmp_path: Path) -> None:
    expected = {"schema_version": 1, "seeds": [100, 101], "promotion_authorized": False}
    digest = _publish_json_pair(tmp_path / "artifact.json", expected)
    assert _expect_artifact(tmp_path, "artifact.json", expected) == digest


@pytest.mark.parametrize(
    "respelled",
    [
        {"schema_version": True, "seeds": [100, 101], "promotion_authorized": False},
        {"schema_version": 1, "seeds": [100.0, 101], "promotion_authorized": False},
        {"schema_version": 1, "seeds": [100, 101], "promotion_authorized": 0},
    ],
)
def test_expect_artifact_refuses_respelled_pair(
    tmp_path: Path, respelled: dict[str, Any]
) -> None:
    expected = {"schema_version": 1, "seeds": [100, 101], "promotion_authorized": False}
    raw = canonical_json_bytes(respelled)
    digest = hashlib.sha256(raw).hexdigest()
    (tmp_path / "artifact.json").write_bytes(raw)
    (tmp_path / "artifact.json.sha256").write_bytes(f"{digest}\n".encode("ascii"))
    with pytest.raises(ForagerMatchedCampaignError, match="differs from rebuilt inputs"):
        _expect_artifact(tmp_path, "artifact.json", expected)


def test_completion_summary_common_accepts_genuine_summary() -> None:
    context = _fake_context()
    receipt_index, score_evidence, request = _fake_evidence()
    _validate_completion_summary_common(
        context, receipt_index, score_evidence, request, _genuine_summary()
    )


@pytest.mark.parametrize(
    "field,respelled",
    [
        ("promotion_authorized", 0),
        ("promotion_authorized", 0.0),
        ("external_verification_required", 1),
        ("candidate_count", 3.0),
        ("seed_count", 2.0),
        ("completed_cell_count", 6.0),
    ],
)
def test_completion_summary_common_refuses_respelled_authority_leaves(
    field: str, respelled: Any
) -> None:
    context = _fake_context()
    receipt_index, score_evidence, request = _fake_evidence()
    summary = {**_genuine_summary(), field: respelled}
    with pytest.raises(
        ForagerMatchedCampaignError, match="common closure/authority invariants"
    ):
        _validate_completion_summary_common(
            context, receipt_index, score_evidence, request, summary
        )


def test_open_completion_summary_accepts_genuine_summary() -> None:
    context = _fake_context()
    receipt_index, score_evidence, request = _fake_evidence()
    _validate_open_completion_summary(
        context, receipt_index, score_evidence, request, _genuine_summary()
    )


def test_open_completion_summary_refuses_respelled_noncommon_leaf() -> None:
    context = _fake_context()
    receipt_index, score_evidence, request = _fake_evidence()
    summary = {**_genuine_summary(), "selection_created": 0}
    with pytest.raises(ForagerMatchedCampaignError, match="exact v2 schema"):
        _validate_open_completion_summary(
            context, receipt_index, score_evidence, request, summary
        )


def _failure_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": MATCHED_ATTEMPT_FAILURE_SCHEMA_VERSION,
        "classification": "append_only_nonpromoting_failure_record",
        "candidate_id": "cand_1",
        "seed": 100,
        "attempt": "attempt-000001",
        "failure_ordinal": 1,
        "promotion_authorized": False,
        "phase": "candidate_and_scorer",
        "exception_type": "RuntimeError",
        "exception_message_sha256": "4" * 64,
        "raw_binding_present": False,
    }
    payload.update(overrides)
    return payload


def _write_failure_attempt(tmp_path: Path, payload: dict[str, Any]) -> Path:
    attempt = tmp_path / "attempt-000001"
    failures = attempt / "failures"
    failures.mkdir(parents=True)
    _publish_json_pair(failures / "failure-000001.json", payload)
    return attempt


def test_validate_failures_accepts_genuine_record(tmp_path: Path) -> None:
    attempt = _write_failure_attempt(tmp_path, _failure_payload())
    _validate_failures(attempt, "cand_1", 100)


@pytest.mark.parametrize(
    "overrides",
    [
        {"failure_ordinal": True},
        {"seed": 100.0},
        {"promotion_authorized": 0},
    ],
)
def test_validate_failures_refuses_respelled_record(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    attempt = _write_failure_attempt(tmp_path, _failure_payload(**overrides))
    with pytest.raises(ForagerMatchedCampaignError, match="closure drifted"):
        _validate_failures(attempt, "cand_1", 100)
