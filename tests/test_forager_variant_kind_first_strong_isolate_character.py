"""Forager variant kind first strong isolate character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_first_strong_isolate_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\u2068horde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
