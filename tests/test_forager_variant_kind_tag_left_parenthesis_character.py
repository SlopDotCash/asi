"""Forager variant kind tag left parenthesis character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_tag_left_parenthesis_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\U000e0028horde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
