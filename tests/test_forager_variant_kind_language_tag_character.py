"""Forager variant kind language tag character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_language_tag_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\U000e0001horde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
