"""Huge-int fail-closed gate for public paired-comparison records.

``ForagerPairedComparison.__post_init__`` accepts exact ``int`` scalars for
``mean_difference``/``ci_low``/``ci_high``; an int beyond the float64 range
used to leak ``OverflowError`` from ``math.isfinite(val)`` past the gate's
documented ``ValueError`` refusal.
"""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_results import ForagerPairedComparison

pytestmark = pytest.mark.unit

_HUGE = 10**400


def _legal_comparison(**overrides: object) -> ForagerPairedComparison:
    payload: dict[str, object] = {
        "candidate": "cand",
        "baseline": "base",
        "candidate_privileged": False,
        "baseline_privileged": False,
        "metric": "mean_reward",
        "seeds": (0,),
        "mean_difference": 0.5,
        "ci_low": 0.0,
        "ci_high": 1.0,
        "confidence": 0.95,
    }
    payload.update(overrides)
    return ForagerPairedComparison(**payload)  # type: ignore[arg-type]


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_paired_comparison_refuses_huge_int_scalars(huge: int) -> None:
    with pytest.raises(ValueError, match="mean_difference must be a finite float"):
        _legal_comparison(mean_difference=huge)
    with pytest.raises(ValueError, match="ci_high must be a finite float"):
        _legal_comparison(ci_high=huge)


def test_paired_comparison_keeps_ordinary_int_scalars() -> None:
    legal = _legal_comparison(mean_difference=1, ci_low=0, ci_high=2)
    assert legal.mean_difference == 1.0
    assert legal.ci_low == 0.0
    assert legal.ci_high == 2.0
    with pytest.raises(ValueError, match="mean_difference must be a finite float"):
        _legal_comparison(mean_difference=float("inf"))
