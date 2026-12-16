"""Forager variant kind function application character."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_a_kind_with_function_application_character_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta\u2061horde_ac", selection_group="group", config=None)  # type: ignore[arg-type]
