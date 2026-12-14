"""Hostile config identities for IA legacy-state migration helpers."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from alberta_framework.core import intelligence_amplification as mod

_LEGACY_CEREBELLUM = {
    "weights": jnp.zeros((2, 2), dtype=jnp.float32),
    "step_count": jnp.array(0, dtype=jnp.int32),
}
_LEGACY_IA = {
    "cerebellum_state": dict(_LEGACY_CEREBELLUM),
    "cortex_state": {},
    "step_count": jnp.array(0, dtype=jnp.int32),
}


@pytest.mark.parametrize("hostile", [None, 5, "config", {}])
def test_exo_migrate_rejects_hostile_config(hostile) -> None:
    with pytest.raises(TypeError, match=r"config must be an exact"):
        mod.migrate_legacy_exo_cerebellum_state(dict(_LEGACY_CEREBELLUM), config=hostile)


def test_exo_migrate_rejects_config_subclass() -> None:
    class _Subclass(mod.ExoCerebellumConfig):
        pass

    with pytest.raises(TypeError, match=r"config must be an exact"):
        mod.migrate_legacy_exo_cerebellum_state(
            dict(_LEGACY_CEREBELLUM), config=_Subclass.__new__(_Subclass)
        )


@pytest.mark.parametrize("hostile", [None, 5, "config", {}])
def test_ia_migrate_rejects_hostile_config(hostile) -> None:
    with pytest.raises(TypeError, match=r"config must be an exact"):
        mod.migrate_legacy_ia_state(dict(_LEGACY_IA), config=hostile)


def test_ia_migrate_rejects_config_subclass() -> None:
    class _Subclass(mod.IAConfig):
        pass

    with pytest.raises(TypeError, match=r"config must be an exact"):
        mod.migrate_legacy_ia_state(
            dict(_LEGACY_IA), config=_Subclass.__new__(_Subclass)
        )
