"""Host-side hostile-input gates for lifetime-gauntlet helpers."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import pytest

from alberta_framework.streams.gauntlet import (
    LifetimeGauntletStream,
    measure_lifetime_gauntlet_state_nbytes,
    migrate_legacy_lifetime_gauntlet_state,
    save_lifetime_gauntlet_checkpoint,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("state", [None, 5, "abc", {}, [jnp.zeros(3)], (jnp.zeros(3),)])
def test_measure_state_nbytes_rejects_non_state(state: object) -> None:
    with pytest.raises(ValueError, match="state"):
        measure_lifetime_gauntlet_state_nbytes(state)  # type: ignore[arg-type]


def test_measure_state_nbytes_accepts_real_state() -> None:
    stream = LifetimeGauntletStream()
    state = stream.init(jr.key(0, impl="threefry2x32"))
    assert measure_lifetime_gauntlet_state_nbytes(state) > 0


@pytest.mark.parametrize("stream", [None, 5, "stream", {}])
def test_migrate_legacy_state_rejects_non_stream(stream: object) -> None:
    legacy = {
        "key": jr.key(0, impl="threefry2x32"),
        "step_count": jnp.array(0, dtype=jnp.int32),
        "w_fresh": jnp.zeros(2, dtype=jnp.float32),
        "w_c": jnp.zeros(2, dtype=jnp.float32),
        "w_d": jnp.zeros(2, dtype=jnp.float32),
    }
    with pytest.raises(ValueError, match="stream"):
        migrate_legacy_lifetime_gauntlet_state(legacy, stream=stream)  # type: ignore[arg-type]


@pytest.mark.parametrize("stream", [None, 5, "stream"])
def test_save_checkpoint_rejects_non_stream(stream: object) -> None:
    with pytest.raises(ValueError, match="stream"):
        save_lifetime_gauntlet_checkpoint(stream, None, "unused")  # type: ignore[arg-type]


@pytest.mark.parametrize("state", [None, 5, "state", {}])
def test_save_checkpoint_rejects_non_state(state: object) -> None:
    stream = LifetimeGauntletStream()
    with pytest.raises(ValueError, match="state"):
        save_lifetime_gauntlet_checkpoint(stream, state, "unused")  # type: ignore[arg-type]
