"""Forager variant kind left to right embedding character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_left_to_right_embedding_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\u202ahorde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
