"""Forager tuning selection padded report_path."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerTuningSelection,
)


def test_a_padded_report_path_is_refused() -> None:
    with pytest.raises(ForagerMatrixManifestError):
        ForagerTuningSelection(report_path=" report.json ", file_sha256="0" * 64, selected_variants={})
