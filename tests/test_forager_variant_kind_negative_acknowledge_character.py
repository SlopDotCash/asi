"""Forager variant kind negative acknowledge character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_negative_acknowledge_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\x15horde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
