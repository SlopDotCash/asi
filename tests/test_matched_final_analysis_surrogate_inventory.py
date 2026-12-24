"""Surrogate inventory paths must be refused cleanly, never leaked."""
import pytest

from alberta_framework.benchmarks.forager_matched_final_analysis import (
    ForagerMatchedFinalAnalysisError,
    _validate_inventory_payload,
)


def _payload(paths):
    return {
        "schema_version": "alberta.forager_source_inventory.v1",
        "files": [
            {"path": path, "sha256": "a" * 64, "size_bytes": 1, "mode": 0o644}
            for path in paths
        ],
    }


def test_genuine_inventory_paths_still_validate():
    digest = _validate_inventory_payload(
        _payload(["a.py", "café.py", "z.py"]), label="inventory"
    )
    assert len(digest) == 64


@pytest.mark.parametrize(
    "paths",
    [
        ["a\ud800.py"],
        ["a.py", "b\udfff.py"],
        ["dir\ud800/a.py"],
        ["\udc00.py"],
    ],
)
def test_surrogate_inventory_paths_refused_cleanly(paths):
    with pytest.raises(ForagerMatchedFinalAnalysisError, match="path is unsafe"):
        _validate_inventory_payload(_payload(paths), label="inventory")


def test_unsorted_inventory_paths_still_refused():
    with pytest.raises(
        ForagerMatchedFinalAnalysisError, match="not unique canonical order"
    ):
        _validate_inventory_payload(_payload(["b.py", "a.py"]), label="inventory")
