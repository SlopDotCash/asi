"""Forager tuning rule padded metric."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerTuningRule,
)


def test_a_padded_metric_is_refused() -> None:
    with pytest.raises(ForagerMatrixManifestError):
        ForagerTuningRule(metric=" mean_reward ", direction="maximize", statistic="mean", confidence=0.95, bootstrap_resamples=10, bootstrap_seed=1)
