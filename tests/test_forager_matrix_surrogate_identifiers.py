"""Surrogate matrix identifiers must fail closed as manifest errors."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerTuningRule,
    ForagerTuningSelection,
)

pytestmark = pytest.mark.unit


def _rule(metric: str) -> ForagerTuningRule:
    return ForagerTuningRule(
        metric=metric,
        direction="maximize",
        statistic="mean",
        confidence=0.9,
        bootstrap_resamples=10,
        bootstrap_seed=0,
    )


def test_rejects_surrogate_metric() -> None:
    with pytest.raises(ForagerMatrixManifestError, match="must be valid UTF-8"):
        _rule("metric\ud800")


def test_rejects_surrogate_report_path() -> None:
    with pytest.raises(ForagerMatrixManifestError, match="must be valid UTF-8"):
        ForagerTuningSelection(
            report_path="report\ud800.json",
            file_sha256="a" * 64,
            selected_variants={},
        )


def test_ordinary_metric_accepted() -> None:
    assert _rule("metric").metric == "metric"
