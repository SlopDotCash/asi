"""Boundary checks for IPMNIST provenance array identities."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from alberta_framework.benchmarks.ipmnist_provenance import array_identity


def test_array_identity_binds_zero_dimensional_shape() -> None:
    scalar = array_identity(np.array(1.0))
    vector = array_identity(np.array([1.0]))
    assert scalar["shape"] == []
    assert vector["shape"] == [1]
    assert scalar != vector


@pytest.mark.parametrize(
    "shape",
    [(0,), (0, 3), (3, 0)],
)
def test_array_identity_binds_empty_arrays(shape: tuple[int, ...]) -> None:
    identity = array_identity(np.zeros(shape, dtype=np.float32))
    assert identity == {
        "shape": list(shape),
        "dtype": "<f4",
        "sha256": hashlib.sha256(b"").hexdigest(),
    }


@pytest.mark.parametrize(
    "array",
    [
        np.array([object()], dtype=object),
        np.zeros(2, dtype=[("a", "<i4"), ("b", "<f4")]),
        np.zeros(2, dtype=[("a", "<f4"), ("b", "<i4")]),
        np.zeros(2, dtype="V8"),
    ],
    ids=["object", "structured-int-first", "structured-float-first", "void"],
)
def test_array_identity_rejects_dtypes_it_cannot_bind(array: np.ndarray) -> None:
    with pytest.raises(ValueError, match="dtype"):
        array_identity(array)


@pytest.mark.parametrize("value", [[1.0, 2.0], 1.0, None])
def test_array_identity_rejects_non_arrays(value: object) -> None:
    with pytest.raises(ValueError, match="NumPy array"):
        array_identity(value)  # type: ignore[arg-type]


def test_array_identity_keeps_c_order_bytes_for_fortran_layout() -> None:
    values = np.arange(6, dtype=np.int32).reshape(2, 3)
    identity = array_identity(np.asfortranarray(values))
    assert identity == {
        "shape": [2, 3],
        "dtype": "<i4",
        "sha256": hashlib.sha256(values.tobytes(order="C")).hexdigest(),
    }


def test_dependency_versions_rejects_bare_string_and_bad_names() -> None:
    from alberta_framework.benchmarks.ipmnist_provenance import dependency_versions

    assert dependency_versions(("numpy",))["numpy"] is not None
    assert dependency_versions(["definitely-absent-dist-xyz"]) == {
        "definitely-absent-dist-xyz": None
    }
    for bad in ("numpy", b"numpy", (), ["numpy", "NumPy"], [" numpy "], [""], [123], ["../numpy"]):
        with pytest.raises(ValueError, match="distribution|dependencies"):
            dependency_versions(bad)  # type: ignore[arg-type]


def test_repository_specification_identities_require_both_files(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from alberta_framework.benchmarks.ipmnist_provenance import (
        repository_specification_identities,
    )

    (tmp_path / "pyproject.toml").write_text("[project]\n")
    with pytest.raises(ValueError, match="uv.lock"):
        repository_specification_identities(tmp_path)
    (tmp_path / "uv.lock").mkdir()
    with pytest.raises(ValueError, match="uv.lock"):
        repository_specification_identities(tmp_path)
    (tmp_path / "uv.lock").rmdir()
    (tmp_path / "uv.lock").write_text("lock\n")
    identities = repository_specification_identities(tmp_path)
    assert [item["path"] for item in identities] == ["pyproject.toml", "uv.lock"]
    with pytest.raises(ValueError, match="repository_root"):
        repository_specification_identities(str(tmp_path))  # type: ignore[arg-type]


def test_analysis_provenance_rejects_untyped_identity_fields(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from pathlib import Path

    from alberta_framework.benchmarks.ipmnist_provenance import analysis_provenance

    source = tmp_path / "src.py"
    source.write_text("x = 1\n")
    ok = analysis_provenance(command="check", input_paths=[source], sources={"src": source})
    assert ok["command"] == "check"
    bad_calls = [
        dict(command=123, input_paths=[], sources={}),
        dict(command="", input_paths=[], sources={}),
        dict(command="x", input_paths="abc", sources={}),
        dict(command="x", input_paths=[str(source)], sources={}),
        dict(command="x", input_paths=[], sources={"src": str(source)}),
        dict(command="x", input_paths=[], sources={1: source}),
        dict(command="x", input_paths=[], sources={"": source}),
        dict(command="x", input_paths=[], sources={}, repository_root=str(tmp_path)),
        dict(command="x", input_paths=[], sources={}, dependencies="numpy"),
    ]
    for kwargs in bad_calls:
        with pytest.raises(ValueError):
            analysis_provenance(**kwargs)  # type: ignore[arg-type]
    assert Path(source).exists()
