"""Forager variant selection-group tag right parenthesis character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_selection_group_with_tag_right_parenthesis_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta_horde_ac", selection_group="gro\U000e0029up", config=None)  # type: ignore[arg-type]
