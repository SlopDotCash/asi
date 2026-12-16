"""Forager variant kind zero width space character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_zero_width_space_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\u200bhorde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
