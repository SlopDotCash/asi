"""JAX seed sequence validation blank names."""

from __future__ import annotations

import pytest

from alberta_framework._seed_validation import require_unique_jax_seeds


def test_a_blank_name_is_refused() -> None:
    for name in ("", " ", "\t"):
        with pytest.raises(ValueError, match="name"):
            require_unique_jax_seeds([1, 2], name=name)
    assert require_unique_jax_seeds([1, 2], name="seeds") == (1, 2)
