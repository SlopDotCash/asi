"""Huge-int bootstrap confidence must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager import bootstrap_mean_interval

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_bootstrap_refuses_huge_int_confidence(huge: int) -> None:
    with pytest.raises(ValueError, match=r"confidence must lie in \(0, 1\)"):
        bootstrap_mean_interval([1.0, 2.0], confidence=huge)  # type: ignore[arg-type]


def test_bootstrap_keeps_ordinary_confidence() -> None:
    mean, low, high = bootstrap_mean_interval([1.0, 2.0], confidence=0.95, resamples=10)
    assert mean == 1.5 and low <= mean <= high
