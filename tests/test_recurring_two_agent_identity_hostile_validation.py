"""Hostile world/state identities for recurring two-agent helpers."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.streams import recurring_multiagent as mod


class _FakeDuck:
    def _require_state_contract(self, *args, **kwargs) -> None:
        return None

    def state_is_valid(self, *args, **kwargs) -> bool:
        return True

    def to_config(self) -> dict:
        return {}

    @property
    def resource_budget(self):
        class _Budget:
            def to_dict(self) -> dict:
                return {}

        return _Budget()


@pytest.mark.parametrize("hostile", [None, 5, "world", {}, _FakeDuck()])
def test_save_rejects_hostile_world_identity(hostile, tmp_path) -> None:
    with pytest.raises(TypeError, match=r"world must be an exact"):
        mod.save_recurring_two_agent_checkpoint(hostile, None, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt").exists()


def test_save_rejects_world_subclass_identity(tmp_path) -> None:
    class _Subclass(mod.RecurringTwoAgentWorld):
        pass

    with pytest.raises(TypeError, match=r"world must be an exact"):
        mod.save_recurring_two_agent_checkpoint(
            _Subclass.__new__(_Subclass), None, tmp_path / "ckpt"
        )


@pytest.mark.parametrize("hostile", [None, 5, "state", {}])
def test_save_rejects_hostile_state_identity(hostile, tmp_path) -> None:
    world = mod.RecurringTwoAgentWorld.__new__(mod.RecurringTwoAgentWorld)
    with pytest.raises(TypeError, match=r"state must be an exact"):
        mod.save_recurring_two_agent_checkpoint(world, hostile, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt").exists()


@pytest.mark.parametrize("hostile", [None, 5, "world", {}, _FakeDuck()])
def test_migrate_rejects_hostile_world_identity(hostile) -> None:
    with pytest.raises(TypeError, match=r"world must be an exact"):
        mod.migrate_legacy_recurring_two_agent_state({}, world=hostile)


@pytest.mark.parametrize(
    "hostile", [None, 5, "abc", {}, [jnp.zeros(3)], (jnp.zeros(3),)]
)
def test_measure_rejects_non_state(hostile) -> None:
    with pytest.raises(TypeError, match=r"state must be an exact"):
        mod.measure_recurring_two_agent_state_nbytes(hostile)
