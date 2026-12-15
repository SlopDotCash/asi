"""Forager matrix blank tuning report path."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerTuningSelection


def _selection(report_path: str) -> ForagerTuningSelection:
    return ForagerTuningSelection(
        report_path=report_path,
        file_sha256="a" * 64,
        selected_variants={"group": "variant"},
    )


def test_a_blank_report_path_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="report_path"):
            _selection(value)
    assert _selection("report.json").report_path == "report.json"
