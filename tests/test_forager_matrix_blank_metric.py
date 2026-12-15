"""Forager matrix blank tuning metric."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerTuningRule


def _rule(metric: str) -> ForagerTuningRule:
    return ForagerTuningRule(
        metric=metric,
        direction="maximize",
        statistic="mean",
        confidence=0.95,
        bootstrap_resamples=10,
        bootstrap_seed=1,
    )


def test_a_blank_metric_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="metric"):
            _rule(value)
    assert _rule("return").metric == "return"
