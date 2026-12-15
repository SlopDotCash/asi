"""Forager comparison report blank candidate."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_results import ForagerComparisonReport


def test_a_blank_candidate_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="candidate"):
            ForagerComparisonReport(
                candidate=value,
                metric="mean_reward",
                summaries={},
                paired_comparisons=(),
                unpaired_methods=(),
            )
