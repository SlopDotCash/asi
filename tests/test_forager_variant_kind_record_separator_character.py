"""Forager variant kind record separator character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_record_separator_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\x1ehorde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
