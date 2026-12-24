"""Huge-int theorem scalars must fail as ValueError, not OverflowError."""

from __future__ import annotations

import math

import pytest

from alberta_framework.core.resource_manager import (
    finite_candidate_hedge_regret_bound,
    optimal_hedge_learning_rate,
)

pytestmark = pytest.mark.unit

_HUGE = 10**400


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_optimal_hedge_rate_refuses_huge_int_loss_bound(huge: int) -> None:
    with pytest.raises(ValueError, match="loss_bound must be finite"):
        optimal_hedge_learning_rate(2, 10, loss_bound=huge)  # type: ignore[arg-type]


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_regret_bound_refuses_huge_int_scalars(huge: int) -> None:
    with pytest.raises(ValueError, match="learning_rate must be finite"):
        finite_candidate_hedge_regret_bound(2, 10, learning_rate=huge)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="loss_bound must be finite"):
        finite_candidate_hedge_regret_bound(
            2, 10, learning_rate=0.1, loss_bound=huge  # type: ignore[arg-type]
        )


def test_theorem_helpers_keep_ordinary_scalars() -> None:
    assert optimal_hedge_learning_rate(2, 10, loss_bound=2) == pytest.approx(
        math.sqrt(8.0 * math.log(2) / 10) / 2
    )
    assert math.isfinite(finite_candidate_hedge_regret_bound(2, 10, 0.1, loss_bound=1))
    with pytest.raises(ValueError, match="loss_bound must be finite"):
        optimal_hedge_learning_rate(2, 10, loss_bound=float("inf"))
