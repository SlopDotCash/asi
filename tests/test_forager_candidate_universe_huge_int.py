"""Huge-int candidate-universe scalars must fail closed."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matched_candidate_universe import (
    ForagerMatchedCandidateUniverseError,
    _require_finite_real,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_finite_real_refuses_huge_int(huge: int) -> None:
    with pytest.raises(
        ForagerMatchedCandidateUniverseError, match="must be a finite number"
    ):
        _require_finite_real(huge, "score")


def test_ordinary_scalars_still_accepted() -> None:
    assert _require_finite_real(3, "score") == 3.0
    assert _require_finite_real(0.5, "score") == 0.5
