"""Huge-int fail-closed gates for recorded reference-life rewards.

``_require_finite_real`` accepts exact ``int`` rewards before they become
recorded rewards, and ``_validate_riverswim_oracle`` accepts exact ``int``
manifest oracle values; an int beyond the float64 range used to leak
``OverflowError`` from ``float(value)`` past each gate's documented refusal.
"""

from __future__ import annotations

import pytest

from alberta_framework.reference_life import (
    DecisionOwnershipError,
    PendingOutcome,
    ReferenceEnvironmentExecution,
    _require_finite_real,
    _validate_riverswim_oracle,
)

pytestmark = pytest.mark.unit

_HUGE = 10**400


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_finite_real_refuses_huge_int(huge: int) -> None:
    with pytest.raises(ValueError, match="reward must be a finite real number"):
        _require_finite_real("reward", huge)


def test_finite_real_keeps_ordinary_numbers() -> None:
    assert _require_finite_real("reward", 2) == 2.0
    assert _require_finite_real("reward", 0.25) == 0.25
    with pytest.raises(ValueError, match="reward must be a finite real number"):
        _require_finite_real("reward", float("nan"))


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_execution_refuses_huge_int_reward(huge: int) -> None:
    with pytest.raises(ValueError, match="reward"):
        ReferenceEnvironmentExecution(
            command=object(),  # type: ignore[arg-type]
            state=object(),
            applied_action=object(),  # type: ignore[arg-type]
            next_observation=object(),  # type: ignore[arg-type]
            reward=huge,  # type: ignore[arg-type]
            discount=1.0,
            terminated=False,
            truncated=False,
            autoreset=False,
            regime_id=0,
            oracle_reward=0.0,
        )


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_pending_outcome_refuses_huge_int_oracle_reward(huge: int) -> None:
    with pytest.raises(ValueError, match="oracle reward"):
        PendingOutcome(
            transaction=object(),  # type: ignore[arg-type]
            regime_id=0,
            oracle_reward=huge,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_riverswim_oracle_refuses_huge_int(huge: int) -> None:
    with pytest.raises(DecisionOwnershipError, match="RiverSwim oracle"):
        _validate_riverswim_oracle(huge)


def test_riverswim_oracle_keeps_ordinary_numbers() -> None:
    assert _validate_riverswim_oracle(1) == 1.0
    assert _validate_riverswim_oracle(0.5) == 0.5
