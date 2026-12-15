"""Forager comparison report blank summary name."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_results import ForagerComparisonReport


def test_a_blank_summary_name_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="summary names"):
            ForagerComparisonReport(
                candidate="cand",
                metric="mean_reward",
                summaries={value: object()},  # type: ignore[dict-item]
                paired_comparisons=(),
                unpaired_methods=(),
            )
