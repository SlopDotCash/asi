"""Host-side hostile-input gates for recurring two-agent helpers."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.streams.recurring_multiagent import (
    RecurringTwoAgentWorld,
    measure_recurring_two_agent_state_nbytes,
    migrate_legacy_recurring_two_agent_state,
    save_recurring_two_agent_checkpoint,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("state", [None, 5, "abc", {}, [jnp.zeros(3)], (jnp.zeros(3),)])
def test_measure_state_nbytes_rejects_non_state(state: object) -> None:
    with pytest.raises(ValueError, match="state"):
        measure_recurring_two_agent_state_nbytes(state)  # type: ignore[arg-type]


def test_measure_state_nbytes_accepts_real_state() -> None:
    world = RecurringTwoAgentWorld()
    state = world.init(jr.key(0, impl="threefry2x32"))
    assert measure_recurring_two_agent_state_nbytes(state) > 0
    assert world.resource_budget.state_nbytes == measure_recurring_two_agent_state_nbytes(
        state
    )


@pytest.mark.parametrize("world", [None, 5, "world", {}])
def test_migrate_legacy_state_rejects_non_world(world: object) -> None:
    legacy = {
        "key": jr.key(0, impl="threefry2x32"),
        "positions": jnp.zeros(2, dtype=jnp.float32),
        "velocities": jnp.zeros(2, dtype=jnp.float32),
        "nuisance": jnp.zeros((2, 0), dtype=jnp.float32),
        "step_count": jnp.array(0, dtype=jnp.int32),
    }
    with pytest.raises(ValueError, match="world"):
        migrate_legacy_recurring_two_agent_state(legacy, world=world)  # type: ignore[arg-type]


@pytest.mark.parametrize("world", [None, 5, "world"])
def test_save_checkpoint_rejects_non_world(world: object, tmp_path: object) -> None:
    with pytest.raises(ValueError, match="world"):
        save_recurring_two_agent_checkpoint(world, None, "unused")  # type: ignore[arg-type]


@pytest.mark.parametrize("state", [None, 5, "state", {}])
def test_save_checkpoint_rejects_non_state(state: object) -> None:
    world = RecurringTwoAgentWorld()
    with pytest.raises(ValueError, match="state"):
        save_recurring_two_agent_checkpoint(world, state, "unused")  # type: ignore[arg-type]
