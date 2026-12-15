"""Huge-int config/state scalars must fail as ValueError, not OverflowError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager import (
    AlbertaForagerConfig,
    ForagerFeatureConfig,
    ForagerFeatureState,
)

pytestmark = pytest.mark.unit

_HUGE = 10**400


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_feature_config_refuses_huge_int_scalars(huge: int) -> None:
    with pytest.raises(ValueError, match="reward_scale must be a finite positive number"):
        ForagerFeatureConfig(reward_scale=huge)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"reward_trace_decays must lie in \[0, 1\)"):
        ForagerFeatureConfig(reward_trace_decays=(huge,))  # type: ignore[arg-type]


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_feature_state_refuses_huge_int_scalars(huge: int) -> None:
    with pytest.raises(ValueError, match="last_reward must be a finite float"):
        ForagerFeatureState(0, huge, ())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reward_traces values must be finite floats"):
        ForagerFeatureState(0, 0.0, (huge,))  # type: ignore[arg-type]


@pytest.mark.parametrize("huge", [_HUGE, -_HUGE])
def test_agent_config_refuses_huge_int_scalars(huge: int) -> None:
    with pytest.raises(ValueError, match=r"gamma must be finite and lie in \[0, 1\]"):
        AlbertaForagerConfig(gamma=huge)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="temperature must be finite and positive"):
        AlbertaForagerConfig(temperature=huge)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="recurrent_update_bias must be finite"):
        AlbertaForagerConfig(recurrent_update_bias=huge)  # type: ignore[arg-type]


def test_ordinary_int_scalars_still_accepted() -> None:
    assert ForagerFeatureConfig(reward_scale=14).reward_scale == 14
    assert ForagerFeatureState(0, 1, (2,)).last_reward == 1
    assert AlbertaForagerConfig(gamma=1).gamma == 1
