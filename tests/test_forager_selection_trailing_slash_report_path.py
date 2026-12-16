"""Forager tuning selection trailing-slash report_path."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerTuningSelection


def test_a_trailing_slash_report_path_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerTuningSelection(report_path="reports/", file_sha256="0" * 64, selected_variants={"a": "b"})
