"""Forager variant kind hangul filler character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_hangul_filler_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\u3164horde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
