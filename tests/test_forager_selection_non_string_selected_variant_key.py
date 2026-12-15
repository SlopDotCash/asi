"""Forager tuning selection non-string selected-variant key."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerTuningSelection,
)


def test_a_non_string_selected_variant_key_is_refused() -> None:
    with pytest.raises(ForagerMatrixManifestError):
        ForagerTuningSelection(report_path="report.json", file_sha256="0" * 64, selected_variants={1: "b"})  # type: ignore[dict-item]
