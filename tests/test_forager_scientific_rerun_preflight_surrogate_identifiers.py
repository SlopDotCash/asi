"""forager_scientific_rerun_preflight surrogate text must fail closed."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_scientific_rerun_preflight import (
    LocalImageInspection,
    PinnedIdentityRecord,
)

pytestmark = pytest.mark.unit


def _record(path: str) -> PinnedIdentityRecord:
    return PinnedIdentityRecord(
        path=path,
        sha256="0" * 64,
        size_bytes=1,
        required_image_id_occurrences=1,
        registry_references=(),
    )


def test_rejects_surrogate_record_path() -> None:
    with pytest.raises(ValueError, match="record path must be valid UTF-8"):
        _record("records/x\ud800.json")


def test_rejects_surrogate_inspection_detail() -> None:
    with pytest.raises(ValueError, match="detail must be valid UTF-8"):
        LocalImageInspection(
            status="image_absent",
            runtime_executable="/usr/bin/docker",
            observed_image_id=None,
            detail="absent\udfff",
        )


def test_ordinary_text_accepted() -> None:
    assert _record("records/x.json").path == "records/x.json"
    inspection = LocalImageInspection(
        status="image_absent",
        runtime_executable="/usr/bin/docker",
        observed_image_id=None,
        detail="absent",
    )
    assert inspection.detail == "absent"
