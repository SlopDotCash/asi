"""Surrogate probe identifiers must fail closed as qualification errors."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.benchmarks.forager_matched_qualification import (
    ForagerMatchedQualificationError,
    ProbeInvocation,
)

pytestmark = pytest.mark.unit

_SHA = "a" * 64


def _probe(**overrides: object) -> ProbeInvocation:
    fields: dict[str, object] = {
        "candidate_id": "candidate",
        "source_key": "alberta",
        "source_root": Path("/tmp"),
        "probe_path": Path("/tmp/probe"),
        "probe_sha256": _SHA,
        "configuration": Path("/tmp/config"),
        "configuration_sha256": _SHA,
        "entrypoint_path": "entrypoint",
        "entrypoint_sha256": _SHA,
        "entrypoint_family": "family",
        "implementation_kind": "kind",
        "invocation_style": "style",
        "result_root": "result",
        "seed_transport": "transport",
        "expected_agent": "agent",
        "horizon": 1,
    }
    fields.update(overrides)
    return ProbeInvocation(**fields)  # type: ignore[arg-type]


def test_rejects_surrogate_candidate_id() -> None:
    with pytest.raises(ForagerMatchedQualificationError, match="must be valid UTF-8"):
        _probe(candidate_id="candidate\ud800")


def test_rejects_surrogate_entrypoint_path() -> None:
    with pytest.raises(ForagerMatchedQualificationError, match="must be valid UTF-8"):
        _probe(entrypoint_path="entry\ud800")


def test_ordinary_probe_accepted() -> None:
    assert _probe().candidate_id == "candidate"
