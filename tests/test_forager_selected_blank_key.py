"""Forager tuning selection blank selected-variant key."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerTuningSelection,
)


def test_a_blank_selected_variant_key_is_refused() -> None:
    for value in ("", " ", "\t"):
        mapping = {value: "variant-a"}
        with pytest.raises(ForagerMatrixManifestError, match="selected_variants"):
            ForagerTuningSelection(
                report_path="report.json", file_sha256="a" * 64,
                selected_variants=mapping,
            )
