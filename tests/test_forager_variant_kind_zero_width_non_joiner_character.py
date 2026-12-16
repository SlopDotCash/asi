"""Forager variant kind zero width non joiner character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_zero_width_non_joiner_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\u200chorde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
