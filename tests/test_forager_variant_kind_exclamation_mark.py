"""Forager variant kind exclamation mark."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_an_exclamation_mark_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta!horde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
