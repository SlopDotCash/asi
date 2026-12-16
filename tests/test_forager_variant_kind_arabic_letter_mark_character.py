"""Forager variant kind arabic letter mark character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_arabic_letter_mark_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\u061chorde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
