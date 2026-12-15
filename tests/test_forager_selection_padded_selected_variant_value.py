"""Forager tuning selection padded selected-variant value."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerTuningSelection,
)


def test_a_padded_selected_variant_value_is_refused() -> None:
    with pytest.raises(ForagerMatrixManifestError):
        ForagerTuningSelection(report_path="report.json", file_sha256="0" * 64, selected_variants={"a": " b "})
