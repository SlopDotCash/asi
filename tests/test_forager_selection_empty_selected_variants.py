"""Forager tuning selection empty selected_variants."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerTuningSelection,
)


def test_an_empty_selected_variants_is_refused() -> None:
    with pytest.raises(ForagerMatrixManifestError):
        ForagerTuningSelection(report_path="report.json", file_sha256="0" * 64, selected_variants={})
