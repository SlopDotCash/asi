"""Forager tuning selection self-mapped selected_variants."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerTuningSelection


def test_a_self_mapped_selected_variants_entry_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerTuningSelection(report_path="report.json", file_sha256="0" * 64, selected_variants={"a": "a"})
