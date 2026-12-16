"""Hostile input and boundary validation for Forager matched qualification records."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from alberta_framework.benchmarks.forager_matched_qualification import (
    ForagerMatchedQualificationError,
    ProbeInvocation,
    _canonical_json_bytes,
    _decode_json,
    _parse_finite_json_float,
    _plain_json,
)


def _make_probe_invocation() -> ProbeInvocation:
    return ProbeInvocation(
        candidate_id="cand_1",
        source_key="alberta",
        source_root=Path("/source"),
        probe_path=Path("/probe.py"),
        probe_sha256="a" * 64,
        configuration=Path("/config.json"),
        configuration_sha256="b" * 64,
        entrypoint_path="main.py",
        entrypoint_sha256="c" * 64,
        entrypoint_family="ppo",
        implementation_kind="jax",
        invocation_style="module_entrypoint",
        result_root="results",
        seed_transport="flag",
        expected_agent="ppo_agent",
        horizon=1000,
    )


def test_probe_invocation_valid_construction() -> None:
    inv = _make_probe_invocation()
    assert inv.candidate_id == "cand_1"
    assert inv.horizon == 1000


def test_probe_invocation_rejects_invalid_inputs() -> None:
    with pytest.raises(
        ForagerMatchedQualificationError, match="candidate_id must be a non-empty string"
    ):
        inv = _make_probe_invocation()
        ProbeInvocation(
            candidate_id="",
            source_key=inv.source_key,
            source_root=inv.source_root,
            probe_path=inv.probe_path,
            probe_sha256=inv.probe_sha256,
            configuration=inv.configuration,
            configuration_sha256=inv.configuration_sha256,
            entrypoint_path=inv.entrypoint_path,
            entrypoint_sha256=inv.entrypoint_sha256,
            entrypoint_family=inv.entrypoint_family,
            implementation_kind=inv.implementation_kind,
            invocation_style=inv.invocation_style,
            result_root=inv.result_root,
            seed_transport=inv.seed_transport,
            expected_agent=inv.expected_agent,
            horizon=inv.horizon,
        )

    with pytest.raises(ForagerMatchedQualificationError, match="horizon must be a positive int"):
        inv = _make_probe_invocation()
        ProbeInvocation(
            candidate_id=inv.candidate_id,
            source_key=inv.source_key,
            source_root=inv.source_root,
            probe_path=inv.probe_path,
            probe_sha256=inv.probe_sha256,
            configuration=inv.configuration,
            configuration_sha256=inv.configuration_sha256,
            entrypoint_path=inv.entrypoint_path,
            entrypoint_sha256=inv.entrypoint_sha256,
            entrypoint_family=inv.entrypoint_family,
            implementation_kind=inv.implementation_kind,
            invocation_style=inv.invocation_style,
            result_root=inv.result_root,
            seed_transport=inv.seed_transport,
            expected_agent=inv.expected_agent,
            horizon=0,
        )


@pytest.mark.parametrize("field", ["probe_sha256", "configuration_sha256", "entrypoint_sha256"])
def test_probe_invocation_rejects_nonhex_sha256(field: str) -> None:
    inv = _make_probe_invocation()
    with pytest.raises(ForagerMatchedQualificationError, match=f"{field} must be"):
        replace(inv, **{field: "z" * 64})


def test_plain_json_refuses_negative_zero() -> None:
    with pytest.raises(ForagerMatchedQualificationError, match="negative zero"):
        _plain_json(-0.0)
    with pytest.raises(ForagerMatchedQualificationError, match="negative zero"):
        _plain_json({"a": [1, -0.0]})
    assert _plain_json(0.0) == 0.0
    assert _plain_json({"a": [1, 0.0]}) == {"a": [1, 0.0]}


def test_canonical_json_refuses_negative_zero_identity() -> None:
    with pytest.raises(ForagerMatchedQualificationError, match="negative zero"):
        _canonical_json_bytes({"m": -0.0})
    assert _canonical_json_bytes({"m": 0.0}) == b'{"m":0.0}'


def test_parse_and_decode_refuse_negative_zero() -> None:
    for text in ("-0.0", "-0e5", "-0E-3"):
        with pytest.raises(ForagerMatchedQualificationError, match="negative zero"):
            _parse_finite_json_float(text)
    assert _parse_finite_json_float("0.0") == 0.0
    assert _parse_finite_json_float("1.5") == 1.5
    with pytest.raises(ForagerMatchedQualificationError, match="negative zero"):
        _decode_json(b'{"m":-0.0}', "probe")
    assert _decode_json(b'{"m":0.0}', "probe") == {"m": 0.0}
