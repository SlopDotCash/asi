"""Forager variant kind combining grapheme joiner character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_combining_grapheme_joiner_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\u034fhorde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
