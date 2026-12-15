"""Forager tuning selection blank selected-variant value."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerTuningSelection,
)


def test_a_blank_selected_variant_value_is_refused() -> None:
    for value in ("", " ", "\t"):
        mapping = {"variant-a": value}
        with pytest.raises(ForagerMatrixManifestError, match="selected_variants"):
            ForagerTuningSelection(
                report_path="report.json", file_sha256="a" * 64,
                selected_variants=mapping,
            )
