"""Hostile template_key for recurrent-ensemble checkpoint load."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from alberta_framework.core.recurrent_latent_world_model_ensemble import (
    load_recurrent_latent_world_model_ensemble_checkpoint as load_checkpoint,
)

HOSTILE_KEYS = [
    5, "key", [1, 2], {"k": 1}, b"key", 5.5, True,
    jnp.array(1), jnp.zeros((2,), jnp.uint32),
]


@pytest.mark.parametrize("hostile", HOSTILE_KEYS)
def test_load_rejects_hostile_template_key_before_file_read(hostile, tmp_path) -> None:
    with pytest.raises(TypeError, match="template_key"):
        load_checkpoint(tmp_path / "missing", template_key=hostile)


def test_load_valid_template_key_reaches_file_read(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing", template_key=jax.random.key(0))
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing")
