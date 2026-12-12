"""Host-side hostile-input gates for the evidence-manifest entry points."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.evaluation.evidence_manifest import (
    EVIDENCE_SPECS,
    build_evidence_manifest,
    evidence_manifest_exit_code,
    evidence_manifest_json,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("specs", [None, 5, "ab", b"ab", {"spec": 1}])
def test_build_manifest_rejects_non_container_specs(specs: object, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="specs"):
        build_evidence_manifest(tmp_path, specs=specs)  # type: ignore[arg-type]


def test_build_manifest_rejects_generator_specs_instead_of_empty_manifest(
    tmp_path: Path,
) -> None:
    spec = EVIDENCE_SPECS[0]
    with pytest.raises(ValueError, match="specs"):
        build_evidence_manifest(tmp_path, specs=(item for item in [spec]))  # type: ignore[arg-type]


@pytest.mark.parametrize("specs", [[None], ["x"], [5], (None,), [EVIDENCE_SPECS[0], None]])
def test_build_manifest_rejects_non_spec_entries(specs: object, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="specs"):
        build_evidence_manifest(tmp_path, specs=specs)  # type: ignore[arg-type]


@pytest.mark.parametrize("root", [None, 5, "/tmp", b"/tmp"])
def test_build_manifest_rejects_non_path_root(root: object) -> None:
    with pytest.raises(ValueError, match="root"):
        build_evidence_manifest(root, specs=(EVIDENCE_SPECS[0],))  # type: ignore[arg-type]


def test_build_manifest_accepts_list_specs(tmp_path: Path) -> None:
    manifest = build_evidence_manifest(tmp_path, specs=[EVIDENCE_SPECS[0]])
    assert manifest["claim_count"] == 1


@pytest.mark.parametrize("manifest", [None, [], "accepted", 5])
def test_exit_code_rejects_non_mapping_manifest(manifest: object) -> None:
    with pytest.raises(ValueError, match="manifest"):
        evidence_manifest_exit_code(manifest)  # type: ignore[arg-type]


@pytest.mark.parametrize("status", [["accepted"], {"accepted": True}, 0, True])
def test_exit_code_rejects_non_string_status(status: object) -> None:
    with pytest.raises(ValueError, match="overall_status"):
        evidence_manifest_exit_code({"overall_status": status})


def test_exit_code_preserves_known_and_unknown_string_statuses() -> None:
    assert evidence_manifest_exit_code({"overall_status": "accepted"}) == 0
    assert evidence_manifest_exit_code({"overall_status": "not-run"}) == 1
    assert evidence_manifest_exit_code({"overall_status": "bogus"}) == 2
    assert evidence_manifest_exit_code({}) == 2


@pytest.mark.parametrize("manifest", [None, [], "x", 5, {1: 2}, {True: 2}])
def test_manifest_json_rejects_non_manifest_values(manifest: object) -> None:
    with pytest.raises(ValueError, match="manifest"):
        evidence_manifest_json(manifest)  # type: ignore[arg-type]


def test_manifest_json_accepts_string_keyed_dict() -> None:
    assert evidence_manifest_json({"overall_status": "accepted"}) == (
        '{\n  "overall_status": "accepted"\n}\n'
    )
