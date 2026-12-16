"""nuisance_dim must stay inside the signed-int32 byte accounting domain."""

from __future__ import annotations

import pytest

from alberta_framework.streams.recurring_multiagent import (
    BASE_OBSERVATION_DIM,
    RecurringTwoAgentWorld,
)

_INT32_MAX = 2**31 - 1
_MAX_NUISANCE_DIM = _INT32_MAX // 8 - BASE_OBSERVATION_DIM


@pytest.mark.parametrize(
    "nuisance_dim",
    [_MAX_NUISANCE_DIM + 1, _INT32_MAX, 10**12],
)
def test_oversized_nuisance_dim_is_refused_at_construction(nuisance_dim: int) -> None:
    with pytest.raises(ValueError, match="nuisance_dim must keep"):
        RecurringTwoAgentWorld(nuisance_dim=nuisance_dim)


def test_oversized_nuisance_dim_is_refused_from_serialized_config() -> None:
    payload = RecurringTwoAgentWorld().to_config()
    payload["nuisance_dim"] = _MAX_NUISANCE_DIM + 1
    with pytest.raises(ValueError, match="nuisance_dim must keep"):
        RecurringTwoAgentWorld.from_config(payload)


def test_boundary_and_default_nuisance_dim_stay_legal() -> None:
    # Construction alone allocates no nuisance array, so the exact boundary
    # can be checked without materializing the state.
    world = RecurringTwoAgentWorld(nuisance_dim=_MAX_NUISANCE_DIM)
    assert world.observation_dim == BASE_OBSERVATION_DIM + _MAX_NUISANCE_DIM
    assert RecurringTwoAgentWorld(nuisance_dim=0).observation_dim == BASE_OBSERVATION_DIM
    assert RecurringTwoAgentWorld().nuisance_dim == 4
