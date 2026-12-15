"""JAX seed validation blank names."""

from __future__ import annotations

import pytest

from alberta_framework._seed_validation import require_jax_seed


def test_a_blank_name_is_refused() -> None:
    for name in ("", " ", "\t"):
        with pytest.raises(ValueError, match="name"):
            require_jax_seed(3, name=name)
    assert require_jax_seed(3, name="seed") == 3
