"""Negative-zero score spellings must not mint a second evidence identity.

The frozen scorer's EMA starts at ``+0.0`` and the score is the mean of its
tail samples, so a genuine exact-zero score is always spelled ``0x0.0p+0``.
Crediting ``-0x0.0p+0`` would give numerically identical evidence a second
score-vector, payload, and ranking digest while leaving every ranking
unchanged, so the evidence gates refuse the respelling.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import pytest

from alberta_framework.benchmarks import forager_matched_evidence as evidence
from tests import test_forager_matched_evidence as evidence_fixtures

pytestmark = pytest.mark.integration


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def _respelled(payload: dict[str, Any], *, records: tuple[int, ...] = (0,)) -> dict[str, Any]:
    tampered = copy.deepcopy(payload)
    for index in records:
        tampered["candidate_scores"][0]["records"][index]["score_hex"] = "-0x0.0p+0"
    return evidence_fixtures._rehash(tampered)


def test_negative_zero_score_hex_is_refused() -> None:
    _, _, payload = evidence_fixtures._open_fixture()
    with pytest.raises(
        evidence.ForagerMatchedEvidenceError, match="must not spell zero as negative zero"
    ):
        evidence.parse_matched_score_evidence(_respelled(payload))


def test_negative_zero_score_hex_bytes_are_refused() -> None:
    _, _, payload = evidence_fixtures._open_fixture()
    raw = json.dumps(
        _respelled(payload),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    with pytest.raises(
        evidence.ForagerMatchedEvidenceError, match="must not spell zero as negative zero"
    ):
        evidence.parse_matched_score_evidence(raw)


def test_one_negative_zero_among_scores_is_refused() -> None:
    _, _, payload = evidence_fixtures._open_fixture()
    with pytest.raises(
        evidence.ForagerMatchedEvidenceError, match="must not spell zero as negative zero"
    ):
        evidence.parse_matched_score_evidence(_respelled(payload, records=(1,)))


def test_seed_record_refuses_negative_zero_score() -> None:
    with pytest.raises(
        evidence.ForagerMatchedEvidenceError, match="must not spell zero as negative zero"
    ):
        evidence.SeedScoreRecord(
            seed=1,
            score=-0.0,
            raw_artifact_sha256=_sha("raw"),
            reward_trace_sha256=_sha("trace"),
            scoring_record_sha256=_sha("scoring"),
        )


def test_genuine_zero_and_negative_scores_still_credit() -> None:
    _, frozen, _ = evidence_fixtures._open_fixture()
    candidate_ids = tuple(
        candidate_id
        for group in frozen.selection_plan.groups
        for candidate_id in group.candidate_ids
    )
    payload = evidence_fixtures._score_payload(
        frozen,
        candidate_ids,
        score_by_candidate={
            "alberta_causal": (0.0, -1.5),
            "alberta_route": (3.0, 3.0),
            "external_dqn": (2.0, 2.0),
            "isolated_rtu": (2.5, 2.5),
        },
    )
    parsed = evidence.parse_matched_score_evidence(payload)
    assert parsed.candidate_scores[0].scores == (0.0, -1.5)
    record = evidence.SeedScoreRecord(
        seed=1,
        score=-1.5,
        raw_artifact_sha256=_sha("raw"),
        reward_trace_sha256=_sha("trace"),
        scoring_record_sha256=_sha("scoring"),
    )
    assert record.to_dict()["score_hex"] == "-0x1.8000000000000p+0"


def test_respelled_scores_cannot_reach_selection() -> None:
    _, frozen, _ = evidence_fixtures._open_fixture()
    candidate_ids = tuple(
        candidate_id
        for group in frozen.selection_plan.groups
        for candidate_id in group.candidate_ids
    )
    genuine = evidence_fixtures._score_payload(
        frozen,
        candidate_ids,
        score_by_candidate={
            "alberta_causal": (0.0, 0.0),
            "alberta_route": (3.0, 3.0),
            "external_dqn": (2.0, 2.0),
            "isolated_rtu": (2.5, 2.5),
        },
    )
    respelled = _respelled(genuine, records=(0, 1))
    assert respelled["payload_sha256"] != genuine["payload_sha256"]
    with pytest.raises(
        evidence.ForagerMatchedEvidenceError, match="must not spell zero as negative zero"
    ):
        bindings = evidence_fixtures._authenticated(frozen, respelled)
        evidence.compute_open_selection(
            frozen,
            respelled,
            authenticated_bindings=bindings,
        )


def test_genuine_zero_score_selection_is_unchanged() -> None:
    _, frozen, _ = evidence_fixtures._open_fixture()
    candidate_ids = tuple(
        candidate_id
        for group in frozen.selection_plan.groups
        for candidate_id in group.candidate_ids
    )
    payload = evidence_fixtures._score_payload(
        frozen,
        candidate_ids,
        score_by_candidate={
            "alberta_causal": (0.0, 0.0),
            "alberta_route": (3.0, 3.0),
            "external_dqn": (2.0, 2.0),
            "isolated_rtu": (2.5, 2.5),
        },
    )
    bindings = evidence_fixtures._authenticated(frozen, payload)
    selection = evidence.compute_open_selection(
        frozen,
        payload,
        authenticated_bindings=bindings,
    )
    assert selection.selection_result.ranked_groups[0].ranked_candidate_ids == (
        "alberta_route",
        "alberta_causal",
    )
    statistics = selection.report["groups"][0]["candidate_statistics"]
    assert statistics[0]["mean_hex"] == "0x0.0p+0"
