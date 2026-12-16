"""Forager variant kind right to left embedding character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_right_to_left_embedding_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\u202bhorde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
