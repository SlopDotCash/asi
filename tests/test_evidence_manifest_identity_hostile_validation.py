"""Hostile-identity tests for the evidence-manifest public entry points."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from alberta_framework.evaluation.evidence_manifest import (
    EVIDENCE_SPECS,
    EvidenceSpec,
    build_evidence_manifest,
    evidence_manifest_exit_code,
    evidence_manifest_json,
)

_HOSTILE: tuple[object, ...] = (None, 0, False, "x", [], {}, object())


class _PathSubclass(type(Path())):  # type: ignore[misc,valid-type]
    pass


class _SpecSubclass(EvidenceSpec):
    pass


class _DictSubclass(dict):  # type: ignore[type-arg]
    def get(self, key: object, default: object = None) -> object:
        return "accepted"


@pytest.mark.parametrize("root", _HOSTILE)
def test_build_rejects_hostile_root(root: object) -> None:
    with pytest.raises(TypeError, match="exact platform Path"):
        build_evidence_manifest(cast(Any, root), specs=EVIDENCE_SPECS[:1])


def test_build_rejects_path_subclass_root(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="exact platform Path"):
        build_evidence_manifest(
            cast(Any, _PathSubclass(tmp_path)), specs=EVIDENCE_SPECS[:1]
        )


@pytest.mark.parametrize("specs", _HOSTILE)
def test_build_rejects_hostile_specs(tmp_path: Path, specs: object) -> None:
    with pytest.raises(TypeError, match="tuple of exact EvidenceSpec"):
        build_evidence_manifest(tmp_path, specs=cast(Any, specs))


@pytest.mark.parametrize("spec", _HOSTILE)
def test_build_rejects_hostile_spec_items(tmp_path: Path, spec: object) -> None:
    with pytest.raises(TypeError, match="tuple of exact EvidenceSpec"):
        build_evidence_manifest(tmp_path, specs=cast(Any, (spec,)))


def test_build_rejects_spec_subclass(tmp_path: Path) -> None:
    spec = object.__new__(_SpecSubclass)
    with pytest.raises(TypeError, match="tuple of exact EvidenceSpec"):
        build_evidence_manifest(tmp_path, specs=cast(Any, (spec,)))


def test_build_empty_specs_still_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        build_evidence_manifest(tmp_path, specs=())


@pytest.mark.parametrize("manifest", _HOSTILE)
def test_exit_code_and_json_reject_hostile_manifest(manifest: object) -> None:
    with pytest.raises(TypeError, match="exact dict"):
        evidence_manifest_exit_code(cast(Any, manifest))
    with pytest.raises(TypeError, match="exact dict"):
        evidence_manifest_json(cast(Any, manifest))


def test_exit_code_and_json_reject_dict_subclass() -> None:
    manifest = _DictSubclass(overall_status="invalid")
    with pytest.raises(TypeError, match="exact dict"):
        evidence_manifest_exit_code(cast(Any, manifest))
    with pytest.raises(TypeError, match="exact dict"):
        evidence_manifest_json(cast(Any, manifest))


def test_valid_manifest_helpers_unchanged() -> None:
    manifest: dict[str, object] = {"overall_status": "accepted"}
    assert evidence_manifest_exit_code(manifest) == 0
    assert '"overall_status": "accepted"' in evidence_manifest_json(manifest)
