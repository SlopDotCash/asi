"""Hostile path-identity tests for the UPGD IPMNIST nonpromoting validators."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from alberta_framework.evaluation.upgd_ipmnist_nonpromoting import (
    validate_completed_upgd_ipmnist_run,
    validate_upgd_ipmnist_artifact,
    validate_upgd_ipmnist_partials,
    validate_upgd_ipmnist_reconstructed_provenance,
    validate_upgd_ipmnist_v2_artifact,
    validate_upgd_ipmnist_v2_partials,
)

_HOSTILE_PATHS: tuple[object, ...] = (None, 0, False, "x", b"x", [], {}, object())
_HOSTILE_CONTAINERS: tuple[object, ...] = (
    None,
    0,
    False,
    "ab",
    b"ab",
    {},
    {Path("x")},
    object(),
)


class _PathSubclass(type(Path())):  # type: ignore[misc,valid-type]
    pass


class _ListSubclass(list):  # type: ignore[type-arg]
    def __iter__(self):  # type: ignore[no-untyped-def]
        raise RuntimeError("hostile iteration must not run")


@pytest.mark.parametrize("paths", _HOSTILE_CONTAINERS)
def test_partial_validators_reject_hostile_containers(paths: object) -> None:
    for validate in (validate_upgd_ipmnist_partials, validate_upgd_ipmnist_v2_partials):
        result = validate(cast(Any, paths))
        assert result.valid is False
        assert any("exact list or tuple" in error for error in result.errors)


@pytest.mark.parametrize("item", _HOSTILE_PATHS)
def test_partial_validators_reject_hostile_items(item: object) -> None:
    for validate in (validate_upgd_ipmnist_partials, validate_upgd_ipmnist_v2_partials):
        result = validate(cast(Any, [item]))
        assert result.valid is False
        assert any("exact list or tuple" in error for error in result.errors)


def test_partial_validators_reject_subclasses_without_iterating() -> None:
    for paths in (_ListSubclass([Path("x")]), [_PathSubclass("x")], (_PathSubclass("x"),)):
        for validate in (
            validate_upgd_ipmnist_partials,
            validate_upgd_ipmnist_v2_partials,
        ):
            result = validate(cast(Any, paths))
            assert result.valid is False
            assert any("exact list or tuple" in error for error in result.errors)


@pytest.mark.parametrize("artifact_path", _HOSTILE_PATHS)
def test_artifact_validators_reject_hostile_artifact_path(
    artifact_path: object,
) -> None:
    for validate in (validate_upgd_ipmnist_artifact, validate_upgd_ipmnist_v2_artifact):
        result = validate(cast(Any, artifact_path), [])
        assert result.valid is False
        assert any(
            "artifact_path must be an exact platform Path" in error
            for error in result.errors
        )


@pytest.mark.parametrize("partial_paths", _HOSTILE_CONTAINERS)
def test_artifact_validators_reject_hostile_partial_container(
    partial_paths: object, tmp_path: Path
) -> None:
    for validate in (validate_upgd_ipmnist_artifact, validate_upgd_ipmnist_v2_artifact):
        result = validate(tmp_path / "artifact.json", cast(Any, partial_paths))
        assert result.valid is False
        assert any("partial_paths must be an exact list" in error for error in result.errors)


@pytest.mark.parametrize("root", _HOSTILE_PATHS)
def test_reconstructed_provenance_rejects_hostile_root(
    root: object, tmp_path: Path
) -> None:
    result = validate_upgd_ipmnist_reconstructed_provenance(
        cast(Any, root), tmp_path
    )
    assert result.valid is False
    assert any("root must be an exact platform Path" in error for error in result.errors)


@pytest.mark.parametrize("data_home", _HOSTILE_PATHS)
def test_reconstructed_provenance_rejects_hostile_data_home(
    data_home: object, tmp_path: Path
) -> None:
    result = validate_upgd_ipmnist_reconstructed_provenance(
        tmp_path, cast(Any, data_home)
    )
    assert result.valid is False
    assert any(
        "data_home must be an exact platform Path" in error for error in result.errors
    )


def test_completed_run_rejects_hostile_identities(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.json"
    for kwargs in (
        {"artifact_path": None, "partial_paths": [], "root": tmp_path},
        {"artifact_path": artifact, "partial_paths": "ab", "root": tmp_path},
        {"artifact_path": artifact, "partial_paths": [], "root": _PathSubclass(tmp_path)},
    ):
        result = validate_completed_upgd_ipmnist_run(**cast(Any, kwargs))
        assert result.valid is False
        assert any("exact" in error for error in result.errors)


def test_valid_empty_and_missing_paths_still_fail_closed(tmp_path: Path) -> None:
    assert validate_upgd_ipmnist_partials([]).valid is False
    assert validate_upgd_ipmnist_v2_partials(()).valid is False
    missing = validate_upgd_ipmnist_partials([tmp_path / "missing.json"])
    assert missing.valid is False
    assert missing.errors
    provenance = validate_upgd_ipmnist_reconstructed_provenance(tmp_path, tmp_path)
    assert provenance.valid is False
    assert provenance.errors
