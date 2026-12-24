"""Surrogate comparison identifiers must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_results import ForagerPairedComparison

pytestmark = pytest.mark.unit


def _comparison(**overrides: object) -> ForagerPairedComparison:
    kwargs: dict[str, object] = dict(
        candidate="candidate",
        baseline="baseline",
        candidate_privileged=False,
        baseline_privileged=False,
        metric="mean_reward",
        seeds=(1,),
        mean_difference=0.0,
        ci_low=-1.0,
        ci_high=1.0,
        confidence=0.95,
    )
    kwargs.update(overrides)
    return ForagerPairedComparison(**kwargs)  # type: ignore[arg-type]


def test_rejects_surrogate_candidate() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _comparison(candidate="cand\ud800")


def test_rejects_surrogate_baseline() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _comparison(baseline="base\ud800")


def test_ordinary_comparison_accepted() -> None:
    assert _comparison().candidate == "candidate"
