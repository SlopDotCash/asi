"""Forager variant uppercase selection_group."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_matrix import ForagerMatrixVariant


def test_an_uppercase_selection_group_is_refused() -> None:
    with pytest.raises(ValueError):
        ForagerMatrixVariant(kind="alberta_horde_ac", selection_group="GROUP", config=None)  # type: ignore[arg-type]
