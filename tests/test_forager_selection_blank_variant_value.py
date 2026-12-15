"""Forager tuning selection blank variant value."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerTuningSelection,
)


def test_a_blank_variant_value_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ForagerMatrixManifestError, match="selected_variants"):
            ForagerTuningSelection(
                report_path="report.json",
                file_sha256="0" * 64,
                selected_variants={"group": value},
            )
