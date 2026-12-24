"""Seed-validator label identity contracts."""

from __future__ import annotations

import pytest

from alberta_framework._seed_validation import (
    require_jax_seed,
    require_unique_jax_seeds,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "name",
    [
        "",
        "   ",
        "seed\nforged",
        "seed\rforged",
        "seed\x00",
        "seed\x7f",
        "seed\ud800",
    ],
)
def test_require_jax_seed_rejects_unrecordable_name(name: str) -> None:
    with pytest.raises(ValueError, match="non-blank single-line"):
        require_jax_seed(0, name=name)


@pytest.mark.parametrize("name", ["", "seeds\nforged", "seeds\udfff"])
def test_require_unique_jax_seeds_rejects_unrecordable_name(name: str) -> None:
    with pytest.raises(ValueError, match="non-blank single-line"):
        require_unique_jax_seeds([0, 1], name=name)


def test_seed_validators_keep_ordinary_labels() -> None:
    assert require_jax_seed(7, name="run seed") == 7
    assert require_unique_jax_seeds([0, 1], name="run seeds") == (0, 1)
