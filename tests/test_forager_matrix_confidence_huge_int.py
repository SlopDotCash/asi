"""Huge-int confidence must fail closed as ForagerMatrixManifestError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import (
    ForagerMatrixManifestError,
    ForagerTuningRule,
)

pytestmark = pytest.mark.unit


def _rule(confidence: object) -> ForagerTuningRule:
    return ForagerTuningRule(
        metric="mean_reward",
        direction="maximize",
        statistic="mean",
        confidence=confidence,  # type: ignore[arg-type]
        bootstrap_resamples=10,
        bootstrap_seed=0,
    )


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_tuning_rule_refuses_huge_int_confidence(huge: int) -> None:
    with pytest.raises(ForagerMatrixManifestError, match="confidence must be"):
        _rule(huge)


def test_tuning_rule_keeps_ordinary_confidence() -> None:
    assert _rule(0.95).confidence == 0.95
    with pytest.raises(ForagerMatrixManifestError, match="confidence must be"):
        _rule(1)
