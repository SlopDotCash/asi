"""Forager variant selection-group right to left override character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_selection_group_with_right_to_left_override_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta_horde_ac", selection_group="gro\u202eup", config=None)  # type: ignore[arg-type]
