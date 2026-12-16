"""Forager variant selection-group variation selector character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_selection_group_with_variation_selector_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta_horde_ac", selection_group="gro\ufe0fup", config=None)  # type: ignore[arg-type]
